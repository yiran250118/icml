"""Causal localization primitives:
  1. Multi-seed LoRA layer-block & sublayer (Attn vs. MLP) swapping + Frobenius norms
  2. Cross-order residual activation patching (all tokens vs. Site-B last token)
  3. Logit-Lens observational layer readouts
  4. Matched 2x2 activation steering + unembedding subspace orthogonal projection controls
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")


def extract_layer_index(param_name: str) -> Optional[int]:
    m = re.search(r"\.layers\.(\d+)\.", param_name)
    return int(m.group(1)) if m else None


def lora_block_frobenius_norms(
    peft_model: Any,
    adapter_name: str,
    layer_blocks: Sequence[Tuple[int, int]],
) -> Dict[str, Dict[str, float]]:
    """Compute per-block mean and sum Frobenius norm ||Delta W_l||_F across all LoRA matrices."""
    scaling_by_mod: Dict[str, float] = {}
    A_mats: Dict[str, torch.Tensor] = {}
    B_mats: Dict[str, torch.Tensor] = {}
    for mod_name, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and adapter_name in mod.lora_A:
            scaling_by_mod[mod_name] = float(mod.scaling[adapter_name])
            A_mats[mod_name] = mod.lora_A[adapter_name].weight.detach().float()
            B_mats[mod_name] = mod.lora_B[adapter_name].weight.detach().float()

    out: Dict[str, Dict[str, float]] = {}
    for lo, hi in layer_blocks:
        norms = []
        for mn in A_mats:
            li = extract_layer_index(mn)
            if li is not None and lo <= li <= hi:
                dw = (B_mats[mn] @ A_mats[mn]) * scaling_by_mod[mn]
                norms.append(float(torch.linalg.norm(dw, ord="fro").item()))
        out[f"layers_{lo}_{hi}"] = {
            "count": len(norms),
            "mean_fro": round(float(np.mean(norms)), 3) if norms else 0.0,
            "sum_fro": round(float(np.sum(norms)), 2) if norms else 0.0,
        }
    return out


def build_swapped_adapter_state(
    peft_model: Any,
    base_adapter: str,
    donor_adapter: str,
    swap_layers: Sequence[int],
    sublayer: str = "all",
    target_adapter: str = "swapped",
) -> None:
    """Copy base_adapter into target_adapter, replacing LoRA weights on swap_layers (all/attn/mlp) from donor."""
    swap_set = set(swap_layers)
    allowed = (
        ATTN_MODULES if sublayer == "attn"
        else MLP_MODULES if sublayer == "mlp"
        else ATTN_MODULES + MLP_MODULES
    )
    for mod_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and target_adapter in mod.lora_A):
            continue
        li = extract_layer_index(mod_name)
        in_sub = any(mod_name.endswith(suf) or f".{suf}" in mod_name for suf in allowed)
        src = donor_adapter if (li in swap_set and in_sub) else base_adapter
        with torch.no_grad():
            mod.lora_A[target_adapter].weight.copy_(mod.lora_A[src].weight)
            mod.lora_B[target_adapter].weight.copy_(mod.lora_B[src].weight)


@torch.inference_mode()
def residual_activation_patch_logits(
    peft_model: Any,
    tokenizer: Any,
    token_id_seqs: Sequence[Sequence[int]],
    target_adapter: str,
    donor_adapter: str,
    patch_layer: int,
    device: torch.device,
    site_b_only: bool = False,
    batch_size: int = 32,
) -> torch.Tensor:
    """Patch donor's residual stream output at patch_layer (1-indexed) into target_adapter on identical inputs."""
    base_model = peft_model.get_base_model()
    layer_mod = base_model.model.layers[patch_layer - 1]
    all_logits: List[torch.Tensor] = []

    for i in range(0, len(token_id_seqs), batch_size):
        chunk = token_id_seqs[i:i + batch_size]
        max_len = max(len(x) for x in chunk)
        ii = torch.full((len(chunk), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, seq in enumerate(chunk):
            ii[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            am[bi, :len(seq)] = 1
            last_pos.append(len(seq) - 1)

        # 1. Capture donor residual at patch_layer
        captured: List[torch.Tensor] = []

        def capture_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h.detach().clone())

        peft_model.set_adapter(donor_adapter)
        h_cap = layer_mod.register_forward_hook(capture_hook)
        try:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                _ = base_model.model(input_ids=ii, attention_mask=am, use_cache=False)
        finally:
            h_cap.remove()
        donor_h = captured[0]

        # 2. Inject donor residual into target_adapter at patch_layer
        def patch_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if site_b_only:
                h_new = h.clone()
                for bi, pos in enumerate(last_pos):
                    h_new[bi, pos, :] = donor_h[bi, pos, :]
            else:
                h_new = donor_h
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        peft_model.set_adapter(target_adapter)
        h_pat = layer_mod.register_forward_hook(patch_hook)
        try:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                hs = base_model.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
                lh = torch.stack([hs[bi, pos] for bi, pos in enumerate(last_pos)], dim=0)
                all_logits.append(base_model.lm_head(lh).float().cpu())
        finally:
            h_pat.remove()

    return torch.cat(all_logits, dim=0)


@torch.inference_mode()
def logit_lens_layer_logits(
    peft_model: Any,
    tokenizer: Any,
    token_id_seqs: Sequence[Sequence[int]],
    layers: Sequence[int],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[int, torch.Tensor]:
    """Project intermediate residual states through the final RMSNorm + frozen output projection."""
    base_model = peft_model.get_base_model()
    out_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    for i in range(0, len(token_id_seqs), batch_size):
        chunk = token_id_seqs[i:i + batch_size]
        max_len = max(len(x) for x in chunk)
        ii = torch.full((len(chunk), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, seq in enumerate(chunk):
            ii[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            am[bi, :len(seq)] = 1
            last_pos.append(len(seq) - 1)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            hs_all = base_model.model(
                input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False
            ).hidden_states
            for l in layers:
                lh = torch.stack([hs_all[l][bi, pos] for bi, pos in enumerate(last_pos)], dim=0)
                normed = base_model.model.norm(lh)
                out_by_layer[l].append(base_model.lm_head(normed).float().cpu())
    return {l: torch.cat(v, dim=0) for l, v in out_by_layer.items()}


def decompose_unembedding_subspace(
    direction: np.ndarray,
    unembed_rows: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decompose unit direction v into component inside span(U) and component orthogonal to span(U).

    Used for Site-B (emotion unembedding U_emo) and Site-A (punctuation unembedding U_punct)
    subspace controls (Section 5.2, Makelov et al., 2024).
    """
    v = np.asarray(direction, dtype=np.float64)
    v = v / max(np.linalg.norm(v), 1e-12)
    q, _ = np.linalg.qr(np.asarray(unembed_rows, dtype=np.float64).T)
    proj = q @ (q.T @ v)
    orth = v - proj
    frac_in_u = float(np.linalg.norm(proj))
    proj_unit = proj / max(np.linalg.norm(proj), 1e-12)
    orth_unit = orth / max(np.linalg.norm(orth), 1e-12)
    return proj_unit.astype(np.float32), orth_unit.astype(np.float32), frac_in_u


@torch.inference_mode()
def steered_last_token_logits(
    peft_model: Any,
    tokenizer: Any,
    token_id_seqs: Sequence[Sequence[int]],
    steer_layer: int,
    steer_vecs: torch.Tensor,
    alpha: float,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Apply h_l <- h_l + alpha * v_i at the final token of steer_layer (1-indexed) and return logits."""
    base_model = peft_model.get_base_model()
    layer_mod = base_model.model.layers[steer_layer - 1]
    all_logits: List[torch.Tensor] = []

    for i in range(0, len(token_id_seqs), batch_size):
        chunk = token_id_seqs[i:i + batch_size]
        vb = steer_vecs[i:i + len(chunk)].to(device=device, dtype=torch.bfloat16)
        max_len = max(len(x) for x in chunk)
        ii = torch.full((len(chunk), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, seq in enumerate(chunk):
            ii[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            am[bi, :len(seq)] = 1
            last_pos.append(len(seq) - 1)

        def steer_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            for bi, pos in enumerate(last_pos):
                h2[bi, pos, :] += alpha * vb[bi]
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        hd = layer_mod.register_forward_hook(steer_hook)
        try:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                hs = base_model.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
                lh = torch.stack([hs[bi, pos] for bi, pos in enumerate(last_pos)], dim=0)
                all_logits.append(base_model.lm_head(lh).float().cpu())
        finally:
            hd.remove()
    return torch.cat(all_logits, dim=0)
