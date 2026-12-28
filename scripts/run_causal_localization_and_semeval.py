import pathlib, subprocess, sys

SCRIPT = r'''
import os, sys, gc, re, json, time, math, random, pathlib, warnings, inspect
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from scipy.stats import binomtest
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed, LogitsProcessor, LogitsProcessorList
from peft import LoraConfig, PeftModel, get_peft_model

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
sys.path.insert(0, "/content/slu-acl")
from comppoe.data import load_benchmark_splits, factorized_slots_first_target, format_slots_first_prompt, parse_factorized, compute_slu_metrics
from comppoe.view_d import LORA_TARGET_MODULES

t0 = time.time()
device = torch.device("cuda:0")
tw = pathlib.Path("/content/drive/MyDrive/thesis_work")
out_dir = tw / "paper1_acl40"
out_dir.mkdir(parents=True, exist_ok=True)
slu = pathlib.Path("/content/slu-acl")
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"

tok = AutoTokenizer.from_pretrained(LLAMA)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(LLAMA, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
base.config.use_cache = True
base.eval()
HAS_L2K = "logits_to_keep" in inspect.signature(base.forward).parameters
print(f"Loaded {LLAMA} (free={torch.cuda.mem_get_info()[0]/1024**3:.2f} GiB, l2k={HAS_L2K}) in {time.time()-t0:.1f}s", flush=True)

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "love", "optimism", "pessimism", "sadness", "surprise", "trust"]
EMO_SET = set(EMOTIONS)
EMO_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
PI_RAND = ["trust", "fear", "joy", "anger", "surprise", "sadness", "anticipation", "love", "disgust", "optimism", "pessimism"]
PI_RANK = {e: i for i, e in enumerate(PI_RAND)}

SE_SYS = (
    "Classify all emotions expressed in the tweet. "
    "Allowed emotions: anger, anticipation, disgust, fear, joy, love, optimism, pessimism, sadness, surprise, trust. "
    'Respond ONLY with compact JSON: {"labels":[...]}.'
)

def load_semeval():
    out = {}
    for sp in ["train", "validation", "test"]:
        p = hf_hub_download("SemEvalWorkshop/sem_eval_2018_task_1", f"subtask5.english/{sp}/0000.parquet",
                            repo_type="dataset", revision="refs/convert/parquet")
        tbl = pq.read_table(p).to_pylist()
        out[sp] = [{"id": str(r["ID"]), "tweet": str(r["Tweet"]), "emotions": [e for e in EMOTIONS if bool(r[e])]} for r in tbl]
    return out

se_data = load_semeval()
def fmt_se_prompt(tweet):
    return tok.apply_chat_template([{"role": "system", "content": SE_SYS}, {"role": "user", "content": tweet}],
                                   tokenize=False, add_generation_prompt=True)

def parse_se(raw):
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("labels"), list):
                seen, out = set(), []
                for x in obj["labels"]:
                    if x in EMO_SET and x not in seen:
                        seen.add(x); out.append(x)
                return out
    except Exception:
        pass
    m2 = re.search(r'"labels"\s*:\s*\[([^\]]*)\]', raw)
    if m2:
        seen, out = set(), []
        for x in re.findall(r'"([^"]+)"', m2.group(1)):
            if x in EMO_SET and x not in seen:
                seen.add(x); out.append(x)
        return out
    return []

def se_metrics(rows, preds):
    n = len(rows)
    y_true = np.zeros((n, len(EMOTIONS)), dtype=int)
    y_pred = np.zeros((n, len(EMOTIONS)), dtype=int)
    jaccs, ems, k3_ems, k2_ovs, lens = [], [], [], [], []
    for i, (r, p) in enumerate(zip(rows, preds)):
        g, pr = set(r["emotions"]), set(p)
        for e in g: y_true[i, EMO_TO_IDX[e]] = 1
        for e in pr: y_pred[i, EMO_TO_IDX[e]] = 1
        u = len(g | pr)
        jaccs.append(1.0 if u == 0 else len(g & pr) / u)
        em = float(g == pr); ems.append(em); lens.append(len(pr))
        if len(g) >= 3: k3_ems.append(em)
        if len(g) <= 2: k2_ovs.append(float(len(pr) > len(g)))
    return {
        "jacc": round(100*float(np.mean(jaccs)), 2),
        "em": round(100*float(np.mean(ems)), 2),
        "k3_em": round(100*float(np.mean(k3_ems)), 2),
        "mac_f1": round(100*float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 2),
        "mic_f1": round(100*float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 2),
        "mac_p": round(100*float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 2),
        "mac_r": round(100*float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 2),
        "k2_ov": round(100*float(np.mean(k2_ovs)), 2),
        "mean_k": round(float(np.mean(lens)), 3),
        "_y_true": y_true, "_y_pred": y_pred, "_jaccs": np.array(jaccs), "_ems": np.array(ems),
    }

def paired_bootstrap_ci(vals_a, vals_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(vals_a, dtype=float), np.asarray(vals_b, dtype=float)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float(np.mean(a[idx] - b[idx])))
    diffs = np.sort(diffs)
    return {
        "diff": round(100*float(np.mean(a - b)), 2),
        "ci95": [round(100*float(diffs[int(0.025*n_boot)]), 2), round(100*float(diffs[int(0.975*n_boot)]), 2)],
    }

def paired_bootstrap_f1_ci(y_true, yp_a, yp_b, avg="macro", n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d0 = float(f1_score(y_true, yp_a, average=avg, zero_division=0) - f1_score(y_true, yp_b, average=avg, zero_division=0))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        fa = f1_score(y_true[idx], yp_a[idx], average=avg, zero_division=0)
        fb = f1_score(y_true[idx], yp_b[idx], average=avg, zero_division=0)
        diffs.append(float(fa - fb))
    diffs = np.sort(diffs)
    return {
        "diff": round(100*d0, 2),
        "ci95": [round(100*float(diffs[int(0.025*n_boot)]), 2), round(100*float(diffs[int(0.975*n_boot)]), 2)],
    }

def mcnemar_p(hit_a, hit_b):
    a, b = np.asarray(hit_a, dtype=int), np.asarray(hit_b, dtype=int)
    w = int(np.sum((a == 1) & (b == 0)))
    l = int(np.sum((a == 0) & (b == 1)))
    p = float(binomtest(min(w, l), w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    return {"w": w, "l": l, "p": p}

STOP_TIDS_LLAMA = [tid for tid in range(len(tok)) if "]" in tok.decode([tid]) and len(tok.decode([tid]).strip()) <= 3]
print("Llama STOP_TIDS:", [(t, tok.decode([t])) for t in STOP_TIDS_LLAMA], flush=True)

class SeStopPenaltyLP(LogitsProcessor):
    def __init__(self, beta_val, stop_tids, plen):
        self.beta_val = float(beta_val); self.stop_tids = stop_tids; self.plen = plen
    def __call__(self, input_ids, scores):
        if self.beta_val == 0.0: return scores
        for bi in range(input_ids.shape[0]):
            gen_txt = tok.decode(input_ids[bi, self.plen:], skip_special_tokens=True)
            if '"labels":["' in gen_txt:
                tail = gen_txt.split('"labels":[', 1)[1]
                if ']' not in tail and len(tail) >= 3:
                    for tid in self.stop_tids:
                        scores[bi, tid] = scores[bi, tid] + self.beta_val
        return scores

def gen_se(mdl_obj, prompts, beta=0.0, bs=128, max_new=56, do_sample=False, temp=0.7):
    tok.padding_side = "left"
    indexed = sorted([(i, len(p), p) for i, p in enumerate(prompts)], key=lambda x: x[1], reverse=True)
    raws = [""] * len(prompts)
    with torch.inference_mode():
        for i in range(0, len(indexed), bs):
            ch_i = indexed[i:i+bs]; ch = [x[2] for x in ch_i]
            enc = tok(ch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            il = enc["input_ids"].shape[1]
            lp = LogitsProcessorList([SeStopPenaltyLP(beta, STOP_TIDS_LLAMA, il)]) if (beta != 0.0 and not do_sample) else None
            gk = dict(max_new_tokens=max_new, do_sample=do_sample, use_cache=True,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            if do_sample: gk["temperature"] = temp; gk["top_p"] = 0.9
            else: gk["temperature"] = None; gk["top_p"] = None
            if HAS_L2K: gk["logits_to_keep"] = 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                g = mdl_obj.generate(**enc, logits_processor=lp, **gk)
            for j, (orig_i, _, _) in enumerate(ch_i):
                raws[orig_i] = tok.decode(g[j, il:], skip_special_tokens=True)
            del enc, g
    return raws

results = {"part7a_lora_causal": {}, "part7b_double_dissoc": {}, "part7c_fixed_perm": {}, "part7d_reconcile": {}}

# ==============================================================================
# PART 7A & 7B: SemEval-2018 Layer-Wise LoRA Causal Swap + 2x2 Double Dissociation
# ==============================================================================
print("\n=== PART 7A: SemEval-2018 Layer-Specific LoRA Ablation & Bidirectional Swap ===", flush=True)
mdl = PeftModel.from_pretrained(base, str(out_dir / "semeval18_canonical/lora"), adapter_name="se_canon", is_trainable=False)
mdl.load_adapter(str(out_dir / "semeval18_random_order/lora"), adapter_name="se_rand", is_trainable=False)
mdl.eval()
bm = mdl.get_base_model()

se_test_prompts = [fmt_se_prompt(r["tweet"]) for r in se_data["test"]]
se_val_prompts = [fmt_se_prompt(r["tweet"]) for r in se_data["validation"]]

mdl.set_adapter("se_canon")
canon_test_raws = gen_se(mdl, se_test_prompts, beta=0.0, bs=128)
canon_test_preds = [parse_se(r) for r in canon_test_raws]

aft_stops, bef_stops, comp_k2 = [], [], []
for idx, (r, pred) in enumerate(zip(se_data["test"], canon_test_preds)):
    g = sorted(r["emotions"]); pset = set(pred); gset = set(g)
    if len(pred) >= 1 and pset < gset:
        pref = sorted(pred)
        missing = sorted(gset - pset)
        if len(missing) == 1:
            miss = missing[0]
            if miss > max(pref): aft_stops.append((r["tweet"], pref, miss, idx))
            else: bef_stops.append((r["tweet"], pref, miss, idx))
    if len(g) == 2 and pset == gset:
        comp_k2.append((r["tweet"], sorted(pred), None, idx))

print(f"Unified SemEval Canonical exact-(K-1) stops: Aft={len(aft_stops)}, Bef={len(bef_stops)}, CompK2={len(comp_k2)}", flush=True)

# Token IDs for each emotion's first token after `,"`
emo_first_tid = {}
sample_p = fmt_se_prompt("test") + '{"labels":["joy","'
base_len = len(tok.encode(sample_p, add_special_tokens=False))
for e in EMOTIONS:
    ids_e = tok.encode(sample_p + e + '"', add_special_tokens=False)
    emo_first_tid[e] = ids_e[base_len]
emo_tids_t = torch.tensor([emo_first_tid[e] for e in EMOTIONS], dtype=torch.long, device=device)

def build_se_cont_ids(items, override_tweet=None):
    seqs = []
    for tw_txt, pref, _, _ in items:
        t_use = override_tweet if override_tweet is not None else tw_txt
        s = fmt_se_prompt(t_use) + '{"labels":' + json.dumps(list(pref), ensure_ascii=False, separators=(",", ":"))[:-1] + ',"'
        seqs.append(tok.encode(s, add_special_tokens=False))
    return seqs

def build_se_prestop_ids(items, override_tweet=None):
    seqs, sids, cids = [], [], []
    for tw_txt, pref, _, _ in items:
        t_use = override_tweet if override_tweet is not None else tw_txt
        ps = fmt_se_prompt(t_use)
        fs = ps + '{"labels":' + json.dumps(list(pref), ensure_ascii=False, separators=(",", ":")) + '}'
        fc = ps + '{"labels":' + json.dumps(list(pref) + [EMOTIONS[0]], ensure_ascii=False, separators=(",", ":")) + '}'
        i1, i2 = tok.encode(fs, add_special_tokens=False), tok.encode(fc, add_special_tokens=False)
        lcp = 0
        while lcp < min(len(i1), len(i2)) - 1 and i1[lcp] == i2[lcp]: lcp += 1
        seqs.append(i1[:max(1, lcp)]); sids.append(i1[lcp]); cids.append(i2[lcp])
    return seqs, sids, cids

def eval_cont_logits(seqs, items, target_override=None):
    # Returns greedy T1, unseen T1, unseen T3, mean prob, mean rank, mean target logit, mean max-comp logit, margin
    t1_g = t1_u = t3_u = 0
    probs, ranks, t_logits, c_logits, margins = [], [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(seqs), 32):
            ch = seqs[i:i+32]; ml = max(len(x) for x in ch)
            ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=device); ls = []
            for bi, x in enumerate(ch):
                ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, :len(x)] = 1; ls.append(len(x)-1)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                hs = bm.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
                lh = torch.stack([hs[bi, p_i] for bi, p_i in enumerate(ls)], 0)
                logits = bm.lm_head(lh).float()
                lps = F.log_softmax(logits, dim=-1)
            for bi in range(len(ch)):
                _, pref, miss, _ = items[i+bi]
                tgt = target_override[i+bi] if target_override is not None else miss
                tid_tgt = emo_first_tid[tgt]
                top_vocab = int(torch.argmax(logits[bi]).item())
                t1_g += int(top_vocab == tid_tgt)
                emo_lg = logits[bi, emo_tids_t].cpu().numpy()
                emo_p = torch.exp(lps[bi, emo_tids_t]).cpu().numpy()
                ti = EMO_TO_IDX[tgt]
                probs.append(float(emo_p[ti]))
                t_lg = float(emo_lg[ti])
                masked = emo_lg.copy()
                for e in pref: masked[EMO_TO_IDX[e]] = -1e9
                order = np.argsort(-masked)
                rk = int(np.where(order == ti)[0][0]) + 1
                ranks.append(rk); t1_u += int(rk == 1); t3_u += int(rk <= 3)
                comp_lg = float(np.max([masked[k] for k in range(len(EMOTIONS)) if k != ti]))
                t_logits.append(t_lg); c_logits.append(comp_lg); margins.append(t_lg - comp_lg)
            del hs, lh, logits, lps, ii, am
    n = len(items)
    return {
        "n": n, "greedy_t1": round(100*t1_g/n, 2), "unseen_t1": round(100*t1_u/n, 2),
        "unseen_t3": round(100*t3_u/n, 2), "mean_prob": round(100*float(np.mean(probs)), 2),
        "mean_rank": round(float(np.mean(ranks)), 2),
        "target_logit": round(float(np.mean(t_logits)), 2),
        "max_comp_logit": round(float(np.mean(c_logits)), 2),
        "logit_margin": round(float(np.mean(margins)), 2),
    }

def eval_prestop_deltas(seqs, sids, cids):
    ds = []
    with torch.inference_mode():
        for i in range(0, len(seqs), 32):
            ch = seqs[i:i+32]; ml = max(len(x) for x in ch)
            ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=device); ls = []
            for bi, x in enumerate(ch):
                ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, :len(x)] = 1; ls.append(len(x)-1)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                hs = bm.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
                lh = torch.stack([hs[bi, p_i] for bi, p_i in enumerate(ls)], 0)
                lps = F.log_softmax(bm.lm_head(lh).float(), dim=-1)
            for bi in range(len(ch)):
                ds.append(float((lps[bi, sids[i+bi]] - lps[bi, cids[i+bi]]).item()))
            del hs, lh, lps, ii, am
    return np.array(ds, dtype=float)

bef_cont_seqs = build_se_cont_ids(bef_stops)
aft_cont_seqs = build_se_cont_ids(aft_stops)
bef_pre_seqs, bef_sids, bef_cids = build_se_prestop_ids(bef_stops)
aft_pre_seqs, aft_sids, aft_cids = build_se_prestop_ids(aft_stops)
k2_pre_seqs, k2_sids, k2_cids = build_se_prestop_ids(comp_k2)

def iter_layer_loras(layer_indices):
    for l in layer_indices:
        for _, m in bm.model.layers[l].named_modules():
            if hasattr(m, "lora_A") and hasattr(m, "scaling"):
                yield l, m

def run_lora_config(cfg_name, active_adapter, off_layers=None, swap_from=None, swap_layers=None, run_full_test=False):
    mdl.set_adapter(active_adapter)
    saved_scales = []
    saved_weights = []
    if off_layers:
        for _, m in iter_layer_loras(off_layers):
            saved_scales.append((m, m.scaling[active_adapter]))
            m.scaling[active_adapter] = 0.0
    if swap_from and swap_layers:
        for _, m in iter_layer_loras(swap_layers):
            wa = m.lora_A[active_adapter].weight.data.clone()
            wb = m.lora_B[active_adapter].weight.data.clone()
            saved_weights.append((m, wa, wb))
            m.lora_A[active_adapter].weight.data.copy_(m.lora_A[swap_from].weight.data)
            m.lora_B[active_adapter].weight.data.copy_(m.lora_B[swap_from].weight.data)
    try:
        bef_m = eval_cont_logits(bef_cont_seqs, bef_stops)
        aft_m = eval_cont_logits(aft_cont_seqs, aft_stops)
        d_bef = eval_prestop_deltas(bef_pre_seqs, bef_sids, bef_cids)
        d_k2 = eval_prestop_deltas(k2_pre_seqs, k2_sids, k2_cids)
        auc = float(roc_auc_score([1]*len(d_k2) + [0]*len(d_bef), np.concatenate([d_k2, d_bef])))
        res = {
            "bef": bef_m, "aft": aft_m,
            "delta_bef": round(float(np.mean(d_bef)), 2),
            "delta_k2": round(float(np.mean(d_k2)), 2),
            "auc_k2_vs_bef": round(auc, 3),
        }
        if run_full_test:
            tr = gen_se(mdl, se_test_prompts, beta=0.0, bs=128)
            tm = se_metrics(se_data["test"], [parse_se(x) for x in tr])
            res["full_test"] = {k: v for k, v in tm.items() if not k.startswith("_")}
        print(f"  [LoRA {cfg_name}] Bef T1={bef_m['greedy_t1']}% (uT3={bef_m['unseen_t3']}%, p={bef_m['mean_prob']}%, m={bef_m['logit_margin']}) | "
              f"Aft T1={aft_m['greedy_t1']}% (p={aft_m['mean_prob']}%) | dBef={res['delta_bef']} AUC={res['auc_k2_vs_bef']}"
              + (f" | Test Jacc={res['full_test']['jacc']} MacF1={res['full_test']['mac_f1']}" if run_full_test else ""), flush=True)
        return res
    finally:
        for m, sc in saved_scales:
            m.scaling[active_adapter] = sc
        for m, wa, wb in saved_weights:
            m.lora_A[active_adapter].weight.data.copy_(wa)
            m.lora_B[active_adapter].weight.data.copy_(wb)

lora_cfgs = [
    ("full_canonical", "se_canon", None, None, None, True),
    ("full_random", "se_rand", None, None, None, True),
    ("canon_early_off_L0_11", "se_canon", range(0, 12), None, None, False),
    ("canon_mid_off_L12_23", "se_canon", range(12, 24), None, None, False),
    ("canon_late_off_L24_31", "se_canon", range(24, 32), None, None, True),
    ("canon_late_off_L20_31", "se_canon", range(20, 32), None, None, False),
    ("swap_canon_to_rand_L24_31", "se_canon", None, "se_rand", range(24, 32), True),
    ("swap_canon_to_rand_L20_31", "se_canon", None, "se_rand", range(20, 32), False),
    ("swap_rand_to_canon_L24_31", "se_rand", None, "se_canon", range(24, 32), True),
    ("swap_rand_to_canon_L20_31", "se_rand", None, "se_canon", range(20, 32), False),
]
for args in lora_cfgs:
    results["part7a_lora_causal"][args[0]] = run_lora_config(*args)

# ==============================================================================
# PART 7B: Strictly Matched 2x2 Double-Dissociation Steering + Wrong-Elicit + Oracle-Free + Pos-0 Hidden Probe
# ==============================================================================
print("\n=== PART 7B: Matched 2x2 Double-Dissociation Steering & Unified SemEval Probing ===", flush=True)
mdl.set_adapter("se_canon")

rng_tr = random.Random(42)
tr_loo_items = []
tr_comp_items = []
for r in se_data["train"]:
    emos = sorted(r["emotions"])
    if len(emos) >= 2:
        for oi in range(len(emos)):
            miss = emos[oi]
            pref = [emos[j] for j in range(len(emos)) if j != oi]
            tr_loo_items.append((r["tweet"], pref, miss, -1))
    if len(emos) >= 1:
        tr_comp_items.append((r["tweet"], emos, None, -1))
rng_tr.shuffle(tr_loo_items)
tr_loo_sub = tr_loo_items[:2200]
# Match prefix length distribution for train STOP vs CONT direction
rng_tr.shuffle(tr_comp_items)
tr_comp_len2 = [x for x in tr_comp_items if len(x[1]) == 2][:800]
tr_incomp_len2 = [x for x in tr_loo_sub if len(x[1]) == 2][:800]
print(f"Train-only estimators: LOO={len(tr_loo_sub)}, STOP(k=2)={len(tr_comp_len2)}, CONT(k=2)={len(tr_incomp_len2)}", flush=True)

def extract_hidden_at_layers(seqs, layers=(24, 28, 32), adapter="se_canon"):
    if adapter is None:
        ctx = mdl.disable_adapter()
    else:
        mdl.set_adapter(adapter)
        ctx = None
    out = {l: [] for l in layers}
    with torch.inference_mode():
        if ctx is not None: ctx.__enter__()
        try:
            for i in range(0, len(seqs), 32):
                ch = seqs[i:i+32]; ml = max(len(x) for x in ch)
                ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device); ls = []
                for bi, x in enumerate(ch):
                    ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, :len(x)] = 1; ls.append(len(x)-1)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hs = bm.model(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
                for l in layers:
                    v = torch.stack([hs[l][bi, p_i] for bi, p_i in enumerate(ls)], 0).float().cpu().numpy()
                    out[l].append(v)
                del hs, ii, am
        finally:
            if ctx is not None: ctx.__exit__(None, None, None)
    return {l: np.concatenate(out[l], axis=0) for l in layers}

tr_cont_seqs = build_se_cont_ids(tr_loo_sub)
tr_pre_seqs, _, _ = build_se_prestop_ids(tr_loo_sub)
tr_stop2_seqs, _, _ = build_se_prestop_ids(tr_comp_len2)
tr_cont2_seqs, _, _ = build_se_prestop_ids(tr_incomp_len2)

H_tr_cont = extract_hidden_at_layers(tr_cont_seqs, layers=(24, 28), adapter="se_canon")
H_tr_pre = extract_hidden_at_layers(tr_pre_seqs, layers=(24, 28, 32), adapter="se_canon")
H_tr_stop2 = extract_hidden_at_layers(tr_stop2_seqs, layers=(24, 28), adapter="se_canon")
H_tr_cont2 = extract_hidden_at_layers(tr_cont2_seqs, layers=(24, 28), adapter="se_canon")

y_tr_loo = np.array([EMO_TO_IDX[x[2]] for x in tr_loo_sub])
mean_diff_cont = {}
mean_diff_pre = {}
stop_gate_dir = {}
for l in (24, 28):
    mu_all_c = H_tr_cont[l].mean(axis=0)
    mu_all_p = H_tr_pre[l].mean(axis=0)
    mean_diff_cont[l] = {}
    mean_diff_pre[l] = {}
    for ci, e in enumerate(EMOTIONS):
        vc = H_tr_cont[l][y_tr_loo == ci].mean(axis=0) - mu_all_c
        mean_diff_cont[l][e] = torch.tensor(vc / (np.linalg.norm(vc) + 1e-8), dtype=torch.bfloat16, device=device)
        vp = H_tr_pre[l][y_tr_loo == ci].mean(axis=0) - mu_all_p
        mean_diff_pre[l][e] = torch.tensor(vp / (np.linalg.norm(vp) + 1e-8), dtype=torch.bfloat16, device=device)
    vg = H_tr_cont2[l].mean(axis=0) - H_tr_stop2[l].mean(axis=0)  # points STOP -> CONT
    stop_gate_dir[l] = torch.tensor(vg / (np.linalg.norm(vg) + 1e-8), dtype=torch.bfloat16, device=device)

# Fit unified L24 & L32 pre-stop probes on train LOO and evaluate on the EXACT SAME n=307 Bef & n=234 Aft cohort!
unified_se_probes = {}
bef_l24_correct_mask = None
bef_probe_pred_labels = None
for aname, ad in [("untuned", None), ("canonical", "se_canon"), ("random_order", "se_rand")]:
    H_tr_a = extract_hidden_at_layers(tr_pre_seqs, layers=(24, 32), adapter=ad) if ad != "se_canon" else {24: H_tr_pre[24], 32: H_tr_pre[32]}
    H_bef_a = extract_hidden_at_layers(bef_pre_seqs, layers=(24, 32), adapter=ad)
    H_aft_a = extract_hidden_at_layers(aft_pre_seqs, layers=(24, 32), adapter=ad)
    unified_se_probes[aname] = {}
    for l in (24, 32):
        mu = H_tr_a[l].mean(0, keepdims=True); sd = H_tr_a[l].std(0, keepdims=True) + 1e-6
        clf = LogisticRegression(C=1000.0, max_iter=500)
        clf.fit((H_tr_a[l] - mu) / sd, y_tr_loo)
        for tag, Hev, its in [("bef_307", H_bef_a[l], bef_stops), ("aft_234", H_aft_a[l], aft_stops)]:
            lg = clf.decision_function((Hev - mu) / sd)
            t1 = t3 = 0; preds_tag = []; corr_tag = []
            for row_l, (_, pref, miss, _) in zip(lg, its):
                rc = row_l.copy()
                for e in pref: rc[EMO_TO_IDX[e]] = -1e9
                o = np.argsort(-rc); yi = EMO_TO_IDX[miss]
                ok1 = int(o[0] == yi); t1 += ok1; t3 += int(yi in o[:3])
                preds_tag.append(EMOTIONS[int(o[0])]); corr_tag.append(bool(ok1))
            unified_se_probes[aname][f"L{l}_{tag}"] = {"t1": round(100*t1/len(its), 1), "t3": round(100*t3/len(its), 1)}
            if aname == "canonical" and l == 24 and tag == "bef_307":
                bef_l24_correct_mask = np.array(corr_tag, dtype=bool)
                bef_probe_pred_labels = preds_tag
        # Combined n=541 (exact 307 Bef + 234 Aft)
        b_m = unified_se_probes[aname][f"L{l}_bef_307"]; a_m = unified_se_probes[aname][f"L{l}_aft_234"]
        unified_se_probes[aname][f"L{l}_all_541"] = {
            "t1": round((b_m["t1"]*len(bef_stops) + a_m["t1"]*len(aft_stops))/(len(bef_stops)+len(aft_stops)), 1),
            "t3": round((b_m["t3"]*len(bef_stops) + a_m["t3"]*len(aft_stops))/(len(bef_stops)+len(aft_stops)), 1),
        }
    print(f"  [Unified SemEval Probe {aname}] {unified_se_probes[aname]}", flush=True)
results["part7b_double_dissoc"]["unified_se_probes_307_234"] = unified_se_probes

# Construct deterministic Wrong-Bef label for each of the 307 Bef stops (alphabetically < max(pref), != miss, not in pref)
wrong_bef_labels = []
rng_w = random.Random(42)
for _, pref, miss, _ in bef_stops:
    cands = [e for e in EMOTIONS if e < max(pref) and e != miss and e not in pref]
    if not cands: cands = [e for e in EMOTIONS if e != miss and e not in pref]
    wrong_bef_labels.append(rng_w.choice(cands))

# Neutral tweet sequences for brute-force control
NEUTRAL_TW = "The meeting is scheduled for tomorrow afternoon at the office."
bef_cont_neutral = build_se_cont_ids(bef_stops, override_tweet=NEUTRAL_TW)

# Random unit vectors (fixed seed, 1 per example)
torch.manual_seed(42)
rand_dirs_307 = torch.randn(len(bef_stops), bm.config.hidden_size, dtype=torch.float32, device=device)
rand_dirs_307 = (rand_dirs_307 / (rand_dirs_307.norm(dim=-1, keepdim=True) + 1e-8)).to(torch.bfloat16)

mdl.set_adapter("se_canon")
orig_pre_deltas = eval_prestop_deltas(bef_pre_seqs, bef_sids, bef_cids)
near_bd_mask = (orig_pre_deltas > 0.0) & (orig_pre_deltas < 1.5)
print(f"Baseline Pre-Stop on n=307 Bef: mean={orig_pre_deltas.mean():.2f}, median={np.median(orig_pre_deltas):.2f}, near-boundary(0..1.5) n={int(near_bd_mask.sum())}", flush=True)

def steer_cont(seqs, items, layer_idx, vecs_per_ex, alpha, target_override=None, subset_mask=None):
    t1_g = t1_u = t3_u = 0; probs, ranks = [], []
    per_ex_t1 = []
    with torch.inference_mode():
        for i in range(0, len(seqs), 32):
            ch = seqs[i:i+32]; ml = max(len(x) for x in ch)
            ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=device); ls = []
            for bi, x in enumerate(ch):
                ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, :len(x)] = 1; ls.append(len(x)-1)
            v_batch = vecs_per_ex[i:i+len(ch)]
            def hook_fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                for bi, p_i in enumerate(ls):
                    h2[bi, p_i, :] = h2[bi, p_i, :] + alpha * v_batch[bi]
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            hd = bm.model.layers[layer_idx - 1].register_forward_hook(hook_fn)
            try:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hs = bm.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
                    lh = torch.stack([hs[bi, p_i] for bi, p_i in enumerate(ls)], 0)
                    logits = bm.lm_head(lh).float()
                    lps = F.log_softmax(logits, dim=-1)
            finally:
                hd.remove()
            for bi in range(len(ch)):
                _, pref, miss, _ = items[i+bi]
                tgt = target_override[i+bi] if target_override is not None else miss
                tid_tgt = emo_first_tid[tgt]
                ok_g = int(int(torch.argmax(logits[bi]).item()) == tid_tgt)
                t1_g += ok_g; per_ex_t1.append(ok_g)
                emo_lg = logits[bi, emo_tids_t].cpu().numpy()
                emo_p = torch.exp(lps[bi, emo_tids_t]).cpu().numpy()
                ti = EMO_TO_IDX[tgt]; probs.append(float(emo_p[ti]))
                masked = emo_lg.copy()
                for e in pref: masked[EMO_TO_IDX[e]] = -1e9
                rk = int(np.where(np.argsort(-masked) == ti)[0][0]) + 1
                ranks.append(rk); t1_u += int(rk == 1); t3_u += int(rk <= 3)
            del hs, lh, logits, lps, ii, am
    n = len(items)
    out = {"greedy_t1": round(100*t1_g/n, 2), "unseen_t1": round(100*t1_u/n, 2), "unseen_t3": round(100*t3_u/n, 2),
           "prob": round(100*float(np.mean(probs)), 2), "rank": round(float(np.mean(ranks)), 2)}
    if subset_mask is not None:
        pa = np.array(per_ex_t1, dtype=float)
        out["probe_ok_t1"] = round(100*float(pa[subset_mask].mean()), 2)
        out["probe_err_t1"] = round(100*float(pa[~subset_mask].mean()), 2)
    return out

def steer_prestop(seqs, sids, cids, layer_idx, vecs_per_ex, alpha):
    ds = []
    with torch.inference_mode():
        for i in range(0, len(seqs), 32):
            ch = seqs[i:i+32]; ml = max(len(x) for x in ch)
            ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=device); ls = []
            for bi, x in enumerate(ch):
                ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, :len(x)] = 1; ls.append(len(x)-1)
            v_batch = vecs_per_ex[i:i+len(ch)]
            def hook_fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                for bi, p_i in enumerate(ls):
                    h2[bi, p_i, :] = h2[bi, p_i, :] + alpha * v_batch[bi]
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            hd = bm.model.layers[layer_idx - 1].register_forward_hook(hook_fn)
            try:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hs = bm.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
                    lh = torch.stack([hs[bi, p_i] for bi, p_i in enumerate(ls)], 0)
                    lps = F.log_softmax(bm.lm_head(lh).float(), dim=-1)
            finally:
                hd.remove()
            for bi in range(len(ch)):
                ds.append(float((lps[bi, sids[i+bi]] - lps[bi, cids[i+bi]]).item()))
            del hs, lh, lps, ii, am
    da = np.array(ds, dtype=float)
    dd = da - orig_pre_deltas
    return {
        "mean_delta": round(float(da.mean()), 2),
        "med_delta": round(float(np.median(da)), 2),
        "mean_shift": round(float(dd.mean()), 2),
        "flip_all": round(100*float(np.mean(da < 0.0)), 2),
        "flip_near_bd": round(100*float(np.mean(da[near_bd_mask] < 0.0)), 2) if near_bd_mask.sum() > 0 else 0.0,
    }

dd_matrix = {}
for l in (24, 28):
    v_tgt_c = torch.stack([mean_diff_cont[l][x[2]] for x in bef_stops])
    v_tgt_p = torch.stack([mean_diff_pre[l][x[2]] for x in bef_stops])
    v_wrg_c = torch.stack([mean_diff_cont[l][w] for w in wrong_bef_labels])
    v_prb_c = torch.stack([mean_diff_cont[l][p] for p in bef_probe_pred_labels])
    v_stp = stop_gate_dir[l].unsqueeze(0).expand(len(bef_stops), -1)
    for alpha in (10.0, 20.0, 30.0):
        k = f"L{l}_a{int(alpha)}"
        dd_matrix[k] = {
            "target_on_cont": steer_cont(bef_cont_seqs, bef_stops, l, v_tgt_c, alpha, subset_mask=bef_l24_correct_mask),
            "wrong_on_cont_true_tgt": steer_cont(bef_cont_seqs, bef_stops, l, v_wrg_c, alpha),
            "wrong_on_cont_wrong_elicit": steer_cont(bef_cont_seqs, bef_stops, l, v_wrg_c, alpha, target_override=wrong_bef_labels),
            "oracle_free_probe_on_cont": steer_cont(bef_cont_seqs, bef_stops, l, v_prb_c, alpha),
            "target_on_neutral_cont": steer_cont(bef_cont_neutral, bef_stops, l, v_tgt_c, alpha),
            "stop_gate_on_cont": steer_cont(bef_cont_seqs, bef_stops, l, v_stp, alpha),
            "rand_on_cont": steer_cont(bef_cont_seqs, bef_stops, l, rand_dirs_307, alpha),
            "target_contdir_on_prestop": steer_prestop(bef_pre_seqs, bef_sids, bef_cids, l, v_tgt_c, alpha),
            "target_predir_on_prestop": steer_prestop(bef_pre_seqs, bef_sids, bef_cids, l, v_tgt_p, alpha),
            "wrong_on_prestop": steer_prestop(bef_pre_seqs, bef_sids, bef_cids, l, v_wrg_c, alpha),
            "stop_gate_on_prestop": steer_prestop(bef_pre_seqs, bef_sids, bef_cids, l, v_stp, alpha),
            "rand_on_prestop": steer_prestop(bef_pre_seqs, bef_sids, bef_cids, l, rand_dirs_307, alpha),
        }
        m = dd_matrix[k]
        print(f"  [2x2 {k}] CONT: Tgt={m['target_on_cont']['greedy_t1']}% (pOk={m['target_on_cont']['probe_ok_t1']}/pErr={m['target_on_cont']['probe_err_t1']}) | "
              f"WrgElicit={m['wrong_on_cont_wrong_elicit']['greedy_t1']}% (p={m['wrong_on_cont_wrong_elicit']['prob']}%) | "
              f"OracleFree={m['oracle_free_probe_on_cont']['greedy_t1']}% | Neutral={m['target_on_neutral_cont']['greedy_t1']}% | "
              f"StopDir->Cont={m['stop_gate_on_cont']['greedy_t1']}% || "
              f"PRESTOP: TgtShift={m['target_contdir_on_prestop']['mean_shift']} (flip {m['target_contdir_on_prestop']['flip_all']}%) | "
              f"TgtPreShift={m['target_predir_on_prestop']['mean_shift']} (flip {m['target_predir_on_prestop']['flip_all']}%) | "
              f"StopDirShift={m['stop_gate_on_prestop']['mean_shift']} (flip {m['stop_gate_on_prestop']['flip_all']}%, nearBd {m['stop_gate_on_prestop']['flip_near_bd']}%)", flush=True)
results["part7b_double_dissoc"]["matrix"] = dd_matrix

# Position-0 Hidden-State Multi-Label Linear Probe (Independent of lm_head, Codex W7!)
print("\n--- Position-0 Residual-Stream Multi-Label Linear Probe (SemEval) ---", flush=True)
se_tr_pos0_rows = se_data["train"][:2500]
se_te_k3_rows = [r for r in se_data["test"] if len(r["emotions"]) >= 3]
se_tr_p0_seqs = [tok.encode(fmt_se_prompt(r["tweet"]) + '{"labels":[', add_special_tokens=False) for r in se_tr_pos0_rows]
se_te_p0_seqs = [tok.encode(fmt_se_prompt(r["tweet"]) + '{"labels":[', add_special_tokens=False) for r in se_te_k3_rows]
Y_tr_p0 = np.zeros((len(se_tr_pos0_rows), len(EMOTIONS)), dtype=int)
for i, r in enumerate(se_tr_pos0_rows):
    for e in r["emotions"]: Y_tr_p0[i, EMO_TO_IDX[e]] = 1
Y_te_p0 = np.zeros((len(se_te_k3_rows), len(EMOTIONS)), dtype=int)
for i, r in enumerate(se_te_k3_rows):
    for e in r["emotions"]: Y_te_p0[i, EMO_TO_IDX[e]] = 1

pos0_hidden_se = {}
for aname, ad in [("untuned", None), ("canonical", "se_canon"), ("random_order", "se_rand")]:
    Htr = extract_hidden_at_layers(se_tr_p0_seqs, layers=(24, 32), adapter=ad)
    Hte = extract_hidden_at_layers(se_te_p0_seqs, layers=(24, 32), adapter=ad)
    pos0_hidden_se[aname] = {}
    for l in (24, 32):
        mu = Htr[l].mean(0, keepdims=True); sd = Htr[l].std(0, keepdims=True) + 1e-6
        clf = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=400))
        clf.fit((Htr[l] - mu) / sd, Y_tr_p0)
        sc = clf.decision_function((Hte[l] - mu) / sd)
        yp = (sc > 0.0).astype(int)
        exk = rec_k = 0.0
        for bi, r in enumerate(se_te_k3_rows):
            k = len(r["emotions"]); g = {EMO_TO_IDX[e] for e in r["emotions"]}
            topk = set(np.argsort(-sc[bi])[:k].tolist())
            exk += float(topk == g); rec_k += len(topk & g) / k
        pos0_hidden_se[aname][f"L{l}"] = {
            "mac_f1": round(100*float(f1_score(Y_te_p0, yp, average="macro", zero_division=0)), 2),
            "exact_k": round(100*exk/len(se_te_k3_rows), 2),
            "rec_k": round(100*rec_k/len(se_te_k3_rows), 2),
        }
    print(f"  [SemEval Pos-0 Hidden Probe {aname}] {pos0_hidden_se[aname]}", flush=True)
results["part7b_double_dissoc"]["semeval_pos0_hidden_probe"] = pos0_hidden_se

# SemEval Single-Source Reconciliation + Bootstrap CIs + Full Precision/Recall/Micro-F1 (Part 7D-SemEval)
print("\n--- SemEval Single-Source Metrics + Paired Bootstrap 95% CIs ---", flush=True)
se_reconcile = {}
se_raw_cache = {}
for aname, ad in [("canonical", "se_canon"), ("random_order", "se_rand")]:
    mdl.set_adapter(ad)
    se_reconcile[aname] = {}
    for beta in [0.0, -0.5, -1.0, -1.5]:
        tr = gen_se(mdl, se_test_prompts, beta=beta, bs=128) if not (aname == "canonical" and beta == 0.0) else canon_test_raws
        m = se_metrics(se_data["test"], [parse_se(x) for x in tr])
        se_raw_cache[(aname, beta)] = m
        se_reconcile[aname][f"beta_{beta}"] = {k: v for k, v in m.items() if not k.startswith("_")}
        print(f"  [SemEval {aname} beta={beta:4.1f}] {se_reconcile[aname][f'beta_{beta}']}", flush=True)
    # 5x Self-Consistency (T=0.7) for exact paired bootstrap CIs
    sc5_runs = []
    for si in range(5):
        set_seed(100 + si)
        tr_s = gen_se(mdl, se_test_prompts, beta=0.0, bs=128, do_sample=True, temp=0.7)
        sc5_runs.append([set(parse_se(x)) for x in tr_s])
    for vname, thresh in [("sc5_maj", 3), ("sc5_vote2", 2), ("sc5_union", 1)]:
        preds_v = []
        for idx in range(len(se_data["test"])):
            cnt = {}
            for run in sc5_runs:
                for e in run[idx]: cnt[e] = cnt.get(e, 0) + 1
            preds_v.append(sorted([e for e, c in cnt.items() if c >= thresh]))
        mv = se_metrics(se_data["test"], preds_v)
        se_raw_cache[(aname, vname)] = mv
        se_reconcile[aname][vname] = {k: v for k, v in mv.items() if not k.startswith("_")}
        print(f"  [SemEval {aname} {vname}] {se_reconcile[aname][vname]}", flush=True)

se_boot = {
    "rand_b15_vs_canon_b05_macf1": paired_bootstrap_f1_ci(se_raw_cache[("random_order", -1.5)]["_y_true"], se_raw_cache[("random_order", -1.5)]["_y_pred"], se_raw_cache[("canonical", -0.5)]["_y_pred"], "macro"),
    "rand_b15_vs_canon_b05_k3em": mcnemar_p([se_raw_cache[("random_order", -1.5)]["_ems"][i] for i, r in enumerate(se_data["test"]) if len(r["emotions"]) >= 3],
                                            [se_raw_cache[("canonical", -0.5)]["_ems"][i] for i, r in enumerate(se_data["test"]) if len(r["emotions"]) >= 3]),
    "rand_b10_vs_canon_sc5_vote2_jacc": paired_bootstrap_ci(se_raw_cache[("random_order", -1.0)]["_jaccs"], se_raw_cache[("canonical", "sc5_vote2")]["_jaccs"]),
    "rand_b10_vs_canon_sc5_vote2_macf1": paired_bootstrap_f1_ci(se_raw_cache[("random_order", -1.0)]["_y_true"], se_raw_cache[("random_order", -1.0)]["_y_pred"], se_raw_cache[("canonical", "sc5_vote2")]["_y_pred"], "macro"),
    "rand_b10_vs_rand_sc5_vote2_macf1": paired_bootstrap_f1_ci(se_raw_cache[("random_order", -1.0)]["_y_true"], se_raw_cache[("random_order", -1.0)]["_y_pred"], se_raw_cache[("random_order", "sc5_vote2")]["_y_pred"], "macro"),
    "rand_b15_vs_canon_sc5_union_macf1": paired_bootstrap_f1_ci(se_raw_cache[("random_order", -1.5)]["_y_true"], se_raw_cache[("random_order", -1.5)]["_y_pred"], se_raw_cache[("canonical", "sc5_union")]["_y_pred"], "macro"),
    "rand_b15_vs_canon_sc5_union_jacc": paired_bootstrap_ci(se_raw_cache[("random_order", -1.5)]["_jaccs"], se_raw_cache[("canonical", "sc5_union")]["_jaccs"]),
}
print("  [SemEval Paired Bootstrap & McNemar]", json.dumps(se_boot), flush=True)
results["part7d_reconcile"]["semeval"] = {"metrics": se_reconcile, "stats": se_boot}

# Free SemEval adapters before Part 7C training
del mdl; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 7C: Arbitrary Fixed Random Permutation (pi_rand) Control on SemEval-2018 (~4.5m)
# ==============================================================================
print("\n=== PART 7C: Arbitrary Fixed Random Permutation (pi_rand) Control on SemEval-2018 ===", flush=True)
perm_lora = out_dir / "semeval18_fixed_perm/lora"
if not (perm_lora / "adapter_config.json").exists():
    perm_lora.mkdir(parents=True, exist_ok=True)
    set_seed(42); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    eos = tok.eos_token
    items_pi = []
    for r in se_data["train"]:
        emos_pi = sorted(r["emotions"], key=lambda e: PI_RANK[e])
        ans = '{"labels":' + json.dumps(emos_pi, ensure_ascii=False, separators=(",", ":")) + '}' + eos
        p_ids = tok.encode(fmt_se_prompt(r["tweet"]), add_special_tokens=False)
        a_ids = tok.encode(ans, add_special_tokens=False)
        items_pi.append((p_ids + a_ids, [-100]*len(p_ids) + a_ids))
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGET_MODULES)
    mdl_pi = get_peft_model(base, lcfg)
    mdl_pi.train()
    opt = torch.optim.AdamW(mdl_pi.parameters(), lr=2e-4, weight_decay=0.01, fused=True)
    micro_bs, accum, n_ep = 16, 2, 3
    steps_per_ep = math.ceil(len(items_pi) / (micro_bs * accum))
    total_steps = steps_per_ep * n_ep
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)
    t_pi = time.time(); gstep = 0
    for ep in range(n_ep):
        random.Random(42 + ep).shuffle(items_pi)
        opt.zero_grad(set_to_none=True)
        acc_c = 0
        for i in range(0, len(items_pi), micro_bs):
            ch = items_pi[i:i+micro_bs]; ml = max(len(x[0]) for x in ch)
            ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
            lb = torch.full((len(ch), ml), -100, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            for bi, (x, y) in enumerate(ch):
                ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                lb[bi, :len(y)] = torch.tensor(y, dtype=torch.long, device=device)
                am[bi, :len(x)] = 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = mdl_pi(input_ids=ii, attention_mask=am, labels=lb, use_cache=False).loss / accum
            loss.backward(); acc_c += 1
            if acc_c == accum or (i + micro_bs >= len(items_pi)):
                torch.nn.utils.clip_grad_norm_(mdl_pi.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                acc_c = 0; gstep += 1
                if gstep % 200 == 0 or gstep == total_steps:
                    print(f"  [Fixed-Perm pi_rand] step {gstep}/{total_steps} ({(time.time()-t_pi)/60:.1f}m)", flush=True)
    mdl_pi.save_pretrained(str(perm_lora))
    del opt, sched, mdl_pi; gc.collect(); torch.cuda.empty_cache()

mdl_pi = PeftModel.from_pretrained(base, str(perm_lora), adapter_name="se_perm", is_trainable=False)
mdl_pi.eval(); bm = mdl_pi.get_base_model()
pi_raws = gen_se(mdl_pi, se_test_prompts, beta=0.0, bs=128)
pi_preds = [parse_se(r) for r in pi_raws]
pi_m = se_metrics(se_data["test"], pi_preds)

# Natural early stops partitioned BOTH by PI_RANK (trained order) AND by Alphabetical (control!)
pi_aft, pi_bef, al_aft, al_bef, pi_k2 = [], [], [], [], []
for idx, (r, pred) in enumerate(zip(se_data["test"], pi_preds)):
    gset, pset = set(r["emotions"]), set(pred)
    if len(pred) >= 1 and pset < gset:
        missing = sorted(gset - pset)
        if len(missing) == 1:
            miss = missing[0]
            pref_pi = sorted(pred, key=lambda e: PI_RANK[e])
            if PI_RANK[miss] > max(PI_RANK[e] for e in pref_pi): pi_aft.append((r["tweet"], pref_pi, miss, idx))
            else: pi_bef.append((r["tweet"], pref_pi, miss, idx))
            if miss > max(pref_pi): al_aft.append((r["tweet"], pref_pi, miss, idx))
            else: al_bef.append((r["tweet"], pref_pi, miss, idx))
    if len(gset) == 2 and pset == gset:
        pi_k2.append((r["tweet"], sorted(pred, key=lambda e: PI_RANK[e]), None, idx))

# 3-way LOO under PI_RANK on SemEval K>=3 (n=3,165 or all K=3)
pi_loo_gt, pi_loo_mid, pi_loo_lt = [], [], []
for r in se_data["test"]:
    if len(r["emotions"]) == 3:
        g_pi = sorted(r["emotions"], key=lambda e: PI_RANK[e])
        pi_loo_lt.append((r["tweet"], [g_pi[1], g_pi[2]], g_pi[0], -1))
        pi_loo_mid.append((r["tweet"], [g_pi[0], g_pi[2]], g_pi[1], -1))
        pi_loo_gt.append((r["tweet"], [g_pi[0], g_pi[1]], g_pi[2], -1))

r_pi_aft = eval_cont_logits(build_se_cont_ids(pi_aft), pi_aft)
r_pi_bef = eval_cont_logits(build_se_cont_ids(pi_bef), pi_bef)
r_al_aft = eval_cont_logits(build_se_cont_ids(al_aft), al_aft)
r_al_bef = eval_cont_logits(build_se_cont_ids(al_bef), al_bef)
r_loo_gt = eval_cont_logits(build_se_cont_ids(pi_loo_gt), pi_loo_gt)
r_loo_mid = eval_cont_logits(build_se_cont_ids(pi_loo_mid), pi_loo_mid)
r_loo_lt = eval_cont_logits(build_se_cont_ids(pi_loo_lt), pi_loo_lt)
d_pi_prem = eval_prestop_deltas(*build_se_prestop_ids(pi_aft + pi_bef))
d_pi_k2 = eval_prestop_deltas(*build_se_prestop_ids(pi_k2))
pi_auc = float(roc_auc_score([1]*len(d_pi_k2) + [0]*len(d_pi_prem), np.concatenate([d_pi_k2, d_pi_prem])))

results["part7c_fixed_perm"] = {
    "pi_rand": PI_RAND,
    "test": {k: v for k, v in pi_m.items() if not k.startswith("_")},
    "nat_pi_aft": r_pi_aft, "nat_pi_bef": r_pi_bef,
    "nat_alpha_aft": r_al_aft, "nat_alpha_bef": r_al_bef,
    "loo_pi_gt_max": r_loo_gt, "loo_pi_mid": r_loo_mid, "loo_pi_lt_min": r_loo_lt,
    "auc": round(pi_auc, 3),
}
print(f"  [Fixed-Perm pi_rand] Test Jacc={pi_m['jacc']} K>=3EM={pi_m['k3_em']} AUC={pi_auc:.3f} | "
      f"Nat_pi Aft/Bef={r_pi_aft['greedy_t1']}/{r_pi_bef['greedy_t1']} (n={len(pi_aft)}/{len(pi_bef)}) | "
      f"Nat_alpha Aft/Bef={r_al_aft['greedy_t1']}/{r_al_bef['greedy_t1']} | "
      f"LOO_pi >max/mid/<min={r_loo_gt['greedy_t1']}/{r_loo_mid['greedy_t1']}/{r_loo_lt['greedy_t1']}", flush=True)

del mdl_pi; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 7D: MixATIS / BlendATIS Single-Source Master Reconciliation + Cross-Seed Cohort + Pos-0 Hidden Probe
# ==============================================================================
print("\n=== PART 7D: MixATIS/BlendATIS Single-Source Reconciliation + Independent Cohort + MixATIS-Val Beta ===", flush=True)
atis_tr, atis_ev, atis_schema = load_benchmark_splits(slu / "datasets", "mixatis")
atis_dev = atis_ev["dev"][0]
atis_test = atis_ev["test"][0]
atis_blend = [r for r in atis_ev["blendx_ood"][0] if r.get("zero_overlap") and r.get("in_vocab")]
atis_k3 = [r for r in atis_blend if len(r["intents"]) == 3]
atis_k2 = [r for r in atis_blend if len(r["intents"]) == 2]
atis_intents = sorted(atis_schema["intents"])
atis_i2i = {c: i for i, c in enumerate(atis_intents)}

cv = tw / "a100_acl40_final/causal_interventions_v17"
atis_adapters = {
    "canonical": str(tw / "a100_final_backups/acl_ablations_a100/mixatis_0x_slots_first_vg/lora_g"),
    "balanced_k": str(next((cv / "mixatis_vg_balanced_k_s42").rglob("adapter_config.json")).parent),
    "reverse_lex": str(next((cv / "mixatis_vg_reverse_lex_s42").rglob("adapter_config.json")).parent),
    "random_order": str(next((cv / "mixatis_vg_random_order_s42").rglob("adapter_config.json")).parent),
}
s123_c = out_dir / "sft_dynamics_v2/canonical_s123/step_206"
if (s123_c / "adapter_config.json").exists():
    atis_adapters["canon_s123"] = str(s123_c)

mdl_a = PeftModel.from_pretrained(base, atis_adapters["canonical"], adapter_name="canonical", is_trainable=False)
for nm in [k for k in atis_adapters if k != "canonical"]:
    mdl_a.load_adapter(atis_adapters[nm], adapter_name=nm, is_trainable=False)
mdl_a.eval(); bm = mdl_a.get_base_model()

def parse_atis_loose(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    txt = m.group(0) if m else raw
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict) and isinstance(obj.get("intents"), list):
            ins = [x for x in obj["intents"] if x in atis_i2i]
            sls = obj.get("slots", []) if isinstance(obj.get("slots"), list) else []
            return sls, list(dict.fromkeys(ins))
    except Exception:
        pass
    m2 = re.search(r'"intents"\s*:\s*\[([^\]]*)\]', txt)
    ins = [x for x in re.findall(r'"([^"]+)"', m2.group(1)) if x in atis_i2i] if m2 else []
    return [], list(dict.fromkeys(ins))

class AtisStopPenaltyLP(LogitsProcessor):
    def __init__(self, beta_val, stop_tids, plen):
        self.beta_val = float(beta_val); self.stop_tids = stop_tids; self.plen = plen
    def __call__(self, input_ids, scores):
        if self.beta_val == 0.0: return scores
        for bi in range(input_ids.shape[0]):
            gen_txt = tok.decode(input_ids[bi, self.plen:], skip_special_tokens=True)
            if '"intents":["' in gen_txt:
                tail = gen_txt.split('"intents":[', 1)[1]
                if ']' not in tail and len(tail) >= 3:
                    for tid in self.stop_tids:
                        scores[bi, tid] = scores[bi, tid] + self.beta_val
        return scores

def gen_atis(aname, rows, beta=0.0, max_new_cap=280, bs=64):
    mdl_a.set_adapter(aname)
    tok.padding_side = "left"
    prompts = [format_slots_first_prompt(tok, r["tokens"], intent_list=None) for r in rows]
    indexed = sorted([(i, len(r["tokens"]), prompts[i]) for i, r in enumerate(rows)], key=lambda x: len(x[2]), reverse=True)
    raws = [""] * len(rows)
    with torch.inference_mode():
        for i in range(0, len(indexed), bs):
            ch_i = indexed[i:i+bs]; ch = [x[2] for x in ch_i]
            max_w = max(x[1] for x in ch_i)
            mn = min(max_new_cap, max(128, 64 + 16 * max_w))
            enc = tok(ch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            il = enc["input_ids"].shape[1]
            lp = LogitsProcessorList([AtisStopPenaltyLP(beta, STOP_TIDS_LLAMA, il)]) if beta != 0.0 else None
            gk = dict(max_new_tokens=mn, do_sample=False, temperature=None, top_p=None, use_cache=True,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            if HAS_L2K: gk["logits_to_keep"] = 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                g = mdl_a.generate(**enc, logits_processor=lp, **gk)
            for j, (orig_i, _, _) in enumerate(ch_i):
                raws[orig_i] = tok.decode(g[j, il:], skip_special_tokens=True)
            del enc, g
    return raws

def eval_atis_split(rows, raws):
    preds = {}
    for r, raw in zip(rows, raws):
        m = re.search(r"\{.*\}", raw, re.S)
        parsed, _ = parse_factorized(m.group(0) if m else raw, r["tokens"], atis_schema, allow_empty_intents=False)
        preds[r["id"]] = parsed
    return compute_slu_metrics(rows, preds)

def eval_blend_split(rows, raws):
    iv_hits, k2_hits, k3_hits, k2_ovs, k3_ex2s, k3_ovs = [], [], [], [], [], []
    nat_stops, sl_map = [], {}
    for r, raw in zip(rows, raws):
        sls, pr = parse_atis_loose(raw)
        sl_map[r["id"]] = sls
        gset, pset = set(r["intents"]), set(pr)
        ok = int(gset == pset); iv_hits.append(ok)
        if len(gset) == 2:
            k2_hits.append(ok); k2_ovs.append(int(len(pset) > 2))
        elif len(gset) == 3:
            k3_hits.append(ok); k3_ovs.append(int(len(pset) > 3))
            is_ex2 = int(len(pset) == 2 and pset < gset)
            k3_ex2s.append(is_ex2)
            if is_ex2: nat_stops.append((r["tokens"], sls, sorted(pset), (gset - pset).pop(), r["id"]))
    n_err = len(k3_hits) - sum(k3_hits)
    return {
        "iv": round(100*float(np.mean(iv_hits)), 2),
        "k2": round(100*float(np.mean(k2_hits)), 2),
        "k2_ov": round(100*float(np.mean(k2_ovs)), 2),
        "k3": round(100*float(np.mean(k3_hits)), 2),
        "k3_ex2_n": int(sum(k3_ex2s)), "k3_err_n": int(n_err),
        "prem_share": round(100*sum(k3_ex2s)/max(n_err, 1), 1),
        "k3_ov": round(100*float(np.mean(k3_ovs)), 2),
        "_iv_hits": np.array(iv_hits), "_k3_hits": np.array(k3_hits), "_nat_stops": nat_stops, "_sl_map": sl_map,
    }

# 1. Unified single-pipeline evaluation for all 4 Llama regimes + Dev/Test/Blend beta sweep for Canon & Random
atis_reconcile = {"regimes": {}, "beta_sweep": {}, "stats": {}, "probes_unified": {}, "pos0_hidden": {}}
canon_bl_raws = None
blend_hits_cache = {}
for nm in ["canonical", "balanced_k", "reverse_lex", "random_order"]:
    t_raw = gen_atis(nm, atis_test, beta=0.0, max_new_cap=320)
    b_raw = gen_atis(nm, atis_blend, beta=0.0, max_new_cap=280)
    tm = eval_atis_split(atis_test, t_raw)
    bm_r = eval_blend_split(atis_blend, b_raw)
    if nm == "canonical":
        canon_bl_raws = b_raw
        canon_sl_map = bm_r["_sl_map"]
        canon_nat_stops = bm_r["_nat_stops"]
    atis_reconcile["regimes"][nm] = {"test": tm, "blend": {k: v for k, v in bm_r.items() if not k.startswith("_")}}
    print(f"  [Unified Llama {nm}] Test OA={tm['OA']} | Blend IV={bm_r['iv']} K2={bm_r['k2']} (ov={bm_r['k2_ov']}%) K3={bm_r['k3']} (prem={bm_r['prem_share']}%, n_nat={bm_r['k3_ex2_n']})", flush=True)

# 1b. Exact unified 555 LOO reconciliation: BOTH unmasked greedy AND prefix-masked unseen Top-1 across all 4 regimes!
atis_reconcile["loo_555_reconcile"] = {}
def slots_pref_early(sls):
    return '{"slots":' + json.dumps(list(sls), ensure_ascii=False, separators=(",", ":")) + ',"intents":['
for nm in ["canonical", "balanced_k", "reverse_lex", "random_order"]:
    mdl_a.set_adapter(nm)
    loo_items_nm = []
    for r in atis_k3:
        gs = sorted(r["intents"]); sl = canon_sl_map[r["id"]]
        for oi in range(3):
            miss = gs[oi]; pref = [gs[j] for j in range(3) if j != oi]
            if nm == "reverse_lex": pref = list(reversed(pref))
            loo_items_nm.append((r["tokens"], sl, pref, miss, r["id"]))
    # Greedy forced continuation
    cps = [format_slots_first_prompt(tok, toks, intent_list=None) + slots_pref_early(sls) + json.dumps(list(pref), ensure_ascii=False, separators=(",", ":"))[1:-1] + ',"'
           for toks, sls, pref, _, _ in loo_items_nm]
    tok.padding_side = "left"
    gk_fc = dict(max_new_tokens=10, do_sample=False, temperature=None, top_p=None, use_cache=True,
                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    if HAS_L2K: gk_fc["logits_to_keep"] = 1
    g_preds = []
    with torch.inference_mode():
        for i in range(0, len(cps), 64):
            enc = tok(cps[i:i+64], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            il = enc["input_ids"].shape[1]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                g = mdl_a.generate(**enc, **gk_fc)
            for j in range(g.shape[0]):
                g_preds.append(tok.decode(g[j, il:], skip_special_tokens=True).split('"')[0].strip())
            del enc, g
    buckets = {"gt": [], "mid": [], "lt": [], "all": []}
    for (_, _, pref, miss, _), fp in zip(loo_items_nm, g_preds):
        ok = int(fp == miss); buckets["all"].append(ok)
        if miss > max(pref): buckets["gt"].append(ok)
        elif miss < min(pref): buckets["lt"].append(ok)
        else: buckets["mid"].append(ok)
    # Cluster-bootstrap 95% CI across 185 BlendATIS K=3 utterances
    arr_all = np.array(buckets["all"]).reshape(len(atis_k3), 3).mean(axis=1)
    rng_b = np.random.default_rng(42)
    boots = sorted([float(arr_all[rng_b.integers(0, len(atis_k3), len(atis_k3))].mean()) for _ in range(2000)])
    atis_reconcile["loo_555_reconcile"][nm] = {
        "greedy_all": round(100*float(np.mean(buckets["all"])), 1),
        "greedy_ci95": [round(100*boots[50], 1), round(100*boots[1950], 1)],
        "greedy_gt": round(100*float(np.mean(buckets["gt"])), 1),
        "greedy_mid": round(100*float(np.mean(buckets["mid"])), 1),
        "greedy_lt": round(100*float(np.mean(buckets["lt"])), 1),
    }
    print(f"  [Unified 555 LOO {nm}] {atis_reconcile['loo_555_reconcile'][nm]}", flush=True)

for nm in ["canonical", "random_order"]:
    atis_reconcile["beta_sweep"][nm] = {}
    for beta in [0.0, -4.0, -6.0, -8.0]:
        d_raw = gen_atis(nm, atis_dev, beta=beta, max_new_cap=320)
        dm = eval_atis_split(atis_dev, d_raw)
        if beta == 0.0:
            tm = atis_reconcile["regimes"][nm]["test"]
            b_raw = canon_bl_raws if nm == "canonical" else gen_atis(nm, atis_blend, beta=0.0, max_new_cap=280)
            bm_r = eval_blend_split(atis_blend, b_raw)
        else:
            t_raw = gen_atis(nm, atis_test, beta=beta, max_new_cap=320)
            tm = eval_atis_split(atis_test, t_raw)
            b_raw = gen_atis(nm, atis_blend, beta=beta, max_new_cap=280)
            bm_r = eval_blend_split(atis_blend, b_raw)
        blend_hits_cache[(nm, beta)] = bm_r
        atis_reconcile["beta_sweep"][nm][str(beta)] = {
            "dev_oa": dm["OA"], "dev_ia": dm["IA"], "test_oa": tm["OA"], "test_ia": tm["IA"],
            "blend_iv": bm_r["iv"], "blend_k2": bm_r["k2"], "blend_k2_ov": bm_r["k2_ov"], "blend_k3": bm_r["k3"],
        }
        print(f"  [Beta {nm} b={beta:4.1f}] Dev OA={dm['OA']} IA={dm['IA']} | Test OA={tm['OA']} | Blend IV={bm_r['iv']} K2={bm_r['k2']} (ov={bm_r['k2_ov']}%) K3={bm_r['k3']}", flush=True)

atis_reconcile["stats"] = {
    "rand_b6_vs_canon_b6_iv": paired_bootstrap_ci(blend_hits_cache[("random_order", -6.0)]["_iv_hits"], blend_hits_cache[("canonical", -6.0)]["_iv_hits"]),
    "rand_b6_vs_canon_b6_iv_mcn": mcnemar_p(blend_hits_cache[("random_order", -6.0)]["_iv_hits"], blend_hits_cache[("canonical", -6.0)]["_iv_hits"]),
    "rand_b6_vs_canon_b6_k3": paired_bootstrap_ci(blend_hits_cache[("random_order", -6.0)]["_k3_hits"], blend_hits_cache[("canonical", -6.0)]["_k3_hits"]),
    "rand_b6_vs_canon_b6_k3_mcn": mcnemar_p(blend_hits_cache[("random_order", -6.0)]["_k3_hits"], blend_hits_cache[("canonical", -6.0)]["_k3_hits"]),
    "rand_b8_vs_canon_b6_k3": paired_bootstrap_ci(blend_hits_cache[("random_order", -8.0)]["_k3_hits"], blend_hits_cache[("canonical", -6.0)]["_k3_hits"]),
    "rand_b8_vs_canon_b6_k3_mcn": mcnemar_p(blend_hits_cache[("random_order", -8.0)]["_k3_hits"], blend_hits_cache[("canonical", -6.0)]["_k3_hits"]),
}
print("  [BlendATIS Paired Bootstrap & McNemar]", json.dumps(atis_reconcile["stats"]), flush=True)

# 2. Independent-Seed Failure Cohort (from canonical_s123 step 206, ZERO post-treatment bias on s42!)
indep_stops = []
if "canon_s123" in atis_adapters:
    s123_raw = gen_atis("canon_s123", atis_blend, beta=0.0, max_new_cap=280)
    s123_bm = eval_blend_split(atis_blend, s123_raw)
    indep_stops = s123_bm["_nat_stops"]
    print(f"Independent-seed (s123) Canonical natural early stops: n={len(indep_stops)} (K3={s123_bm['k3']}%)", flush=True)

# 3. Unified 2,000-sample L24/L32 probes on: 555 LOO + STOP/CONT (exact match!), Canon Nat Stops, Indep s123 Stops, Pre-Decode LOO, & Pos-0 Hidden Probe!
def slots_pref(sls):
    return '{"slots":' + json.dumps(list(sls), ensure_ascii=False, separators=(",", ":")) + ',"intents":['

def build_atis_seqs(items, mode="prestop"):
    seqs, sids, cids = [], [], []
    for toks, sls, pref, _, _ in items:
        ps = format_slots_first_prompt(tok, toks, intent_list=None)
        if mode == "predecode":
            seqs.append(tok.encode(ps, add_special_tokens=False)); sids.append(0); cids.append(0)
        elif mode == "pos0":
            seqs.append(tok.encode(ps + slots_pref(sls), add_special_tokens=False)); sids.append(0); cids.append(0)
        else:
            sp = slots_pref(sls)
            fs = ps + sp + json.dumps(list(pref), ensure_ascii=False, separators=(",", ":"))[1:] + "}"
            fc = ps + sp + json.dumps(list(pref) + [atis_intents[0]], ensure_ascii=False, separators=(",", ":"))[1:] + "}"
            i1, i2 = tok.encode(fs, add_special_tokens=False), tok.encode(fc, add_special_tokens=False)
            lcp = 0
            while lcp < min(len(i1), len(i2)) - 1 and i1[lcp] == i2[lcp]: lcp += 1
            seqs.append(i1[:max(1, lcp)]); sids.append(i1[lcp]); cids.append(i2[lcp])
    return seqs, sids, cids

# Build 555 LOO & 2,000 train LOO
loo_555 = []
for r in atis_k3:
    gs = sorted(r["intents"]); sl = canon_sl_map[r["id"]]
    for oi in range(3):
        loo_555.append((r["tokens"], sl, [gs[j] for j in range(3) if j != oi], gs[oi], r["id"]))

tr_atis_loo = []
for r in atis_tr:
    ins = sorted(set(r["intents"]))
    if len(ins) >= 2:
        sl = json.loads(factorized_slots_first_target(r))["slots"]
        for oi in range(len(ins)):
            tr_atis_loo.append((r["tokens"], sl, [ins[j] for j in range(len(ins)) if j != oi], ins[oi], r["id"]))
random.Random(42).shuffle(tr_atis_loo)
tr_atis_loo = tr_atis_loo[:2000]
y_tr_atis = np.array([atis_i2i[x[3]] for x in tr_atis_loo])

# Canonical STOP vs CONT on exact 555 LOO
loo_pre_seqs, loo_sids, loo_cids = build_atis_seqs(loo_555, "prestop")
mdl_a.set_adapter("canonical")
canon_loo_deltas = eval_prestop_deltas(loo_pre_seqs, loo_sids, loo_cids)
canon_stop_mask = canon_loo_deltas > 0.0
mdl_a.set_adapter("random_order")
rand_loo_deltas = eval_prestop_deltas(loo_pre_seqs, loo_sids, loo_cids)
rand_stop_mask = rand_loo_deltas > 0.0
print(f"555 LOO STOP/CONT counts: Canon STOP={int(canon_stop_mask.sum())}/CONT={int((~canon_stop_mask).sum())} | Rand STOP={int(rand_stop_mask.sum())}/CONT={int((~rand_stop_mask).sum())}", flush=True)

tr_pre_a, _, _ = build_atis_seqs(tr_atis_loo, "prestop")
tr_pdec_a, _, _ = build_atis_seqs(tr_atis_loo, "predecode")
loo_pdec_a, _, _ = build_atis_seqs(loo_555, "predecode")
nat_pre_a, _, _ = build_atis_seqs(canon_nat_stops, "prestop")
nat_pdec_a, _, _ = build_atis_seqs(canon_nat_stops, "predecode")
ind_pre_a, _, _ = build_atis_seqs(indep_stops, "prestop") if indep_stops else ([], [], [])

def ext_atis_layers(seqs, layers=(24, 32), adapter="canonical"):
    if adapter is None:
        ctx = mdl_a.disable_adapter()
    else:
        mdl_a.set_adapter(adapter); ctx = None
    out = {l: [] for l in layers}
    with torch.inference_mode():
        if ctx is not None: ctx.__enter__()
        try:
            for i in range(0, len(seqs), 32):
                ch = seqs[i:i+32]; ml = max(len(x) for x in ch)
                ii = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device); ls = []
                for bi, x in enumerate(ch):
                    ii[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, :len(x)] = 1; ls.append(len(x)-1)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hs = bm.model(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
                for l in layers:
                    out[l].append(torch.stack([hs[l][bi, p_i] for bi, p_i in enumerate(ls)], 0).float().cpu().numpy())
                del hs, ii, am
        finally:
            if ctx is not None: ctx.__exit__(None, None, None)
    return {l: np.concatenate(out[l], axis=0) for l in layers}

for aname, ad in [("untuned", None), ("canonical", "canonical"), ("random_order", "random_order")]:
    H_tr_p = ext_atis_layers(tr_pre_a, (24, 32), ad)
    H_loo_p = ext_atis_layers(loo_pre_a, (24, 32), ad)
    H_nat_p = ext_atis_layers(nat_pre_a, (24, 32), ad)
    H_ind_p = ext_atis_layers(ind_pre_a, (24, 32), ad) if ind_pre_a else None
    H_tr_d = ext_atis_layers(tr_pdec_a, (24, 32), ad)
    H_loo_d = ext_atis_layers(loo_pdec_a, (24, 32), ad)
    H_nat_d = ext_atis_layers(nat_pdec_a, (24, 32), ad)
    atis_reconcile["probes_unified"][aname] = {}
    for l in (24, 32):
        # Pre-stop unified 2,000-sample probe
        mu, sd = H_tr_p[l].mean(0, keepdims=True), H_tr_p[l].std(0, keepdims=True) + 1e-6
        clf = LogisticRegression(C=1000.0, max_iter=500).fit((H_tr_p[l] - mu) / sd, y_tr_atis)
        def sc_items(Hev, its):
            lg = clf.decision_function((Hev - mu) / sd)
            h1, h3 = [], []
            for rl, (_, _, pref, miss, _) in zip(lg, its):
                rc = rl.copy()
                for c in pref: rc[atis_i2i[c]] = -1e9
                o = np.argsort(-rc); yi = atis_i2i[miss]
                h1.append(int(o[0] == yi)); h3.append(int(yi in o[:3]))
            return np.array(h1), np.array(h3)
        lh1, lh3 = sc_items(H_loo_p[l], loo_555)
        nh1, nh3 = sc_items(H_nat_p[l], canon_nat_stops)
        # Pre-decode unified 2,000-sample probe
        mud, sdd = H_tr_d[l].mean(0, keepdims=True), H_tr_d[l].std(0, keepdims=True) + 1e-6
        clfd = LogisticRegression(C=1000.0, max_iter=500).fit((H_tr_d[l] - mud) / sdd, y_tr_atis)
        def sc_items_d(Hev, its):
            lg = clfd.decision_function((Hev - mud) / sdd)
            h1 = []
            for rl, (_, _, pref, miss, _) in zip(lg, its):
                rc = rl.copy()
                for c in pref: rc[atis_i2i[c]] = -1e9
                h1.append(int(np.argmax(rc) == atis_i2i[miss]))
            return round(100*float(np.mean(h1)), 1)
        rec = {
            "predec_nat_t1": sc_items_d(H_nat_d[l], canon_nat_stops),
            "predec_loo_t1": sc_items_d(H_loo_d[l], loo_555),
            "nat_t1": round(100*float(nh1.mean()), 1), "nat_t3": round(100*float(nh3.mean()), 1), "nat_n": len(canon_nat_stops),
            "loo_t1": round(100*float(lh1.mean()), 1), "loo_t3": round(100*float(lh3.mean()), 1),
            "loo_canon_stop_t1": round(100*float(lh1[canon_stop_mask].mean()), 1),
            "loo_canon_cont_t1": round(100*float(lh1[~canon_stop_mask].mean()), 1),
            "loo_rand_stop_t1": round(100*float(lh1[rand_stop_mask].mean()), 1),
            "loo_rand_cont_t1": round(100*float(lh1[~rand_stop_mask].mean()), 1),
        }
        if H_ind_p is not None:
            ih1, ih3 = sc_items(H_ind_p[l], indep_stops)
            rec["indep_s123_nat_t1"] = round(100*float(ih1.mean()), 1)
            rec["indep_s123_nat_t3"] = round(100*float(ih3.mean()), 1)
            rec["indep_s123_n"] = len(indep_stops)
        atis_reconcile["probes_unified"][aname][f"L{l}"] = rec
    print(f"  [Unified ATIS Probe {aname}] {atis_reconcile['probes_unified'][aname]}", flush=True)

# Position-0 Hidden-State Multi-Label Linear Probe on BlendATIS K=3
rng_p0 = random.Random(42)
atis_tr_shuf = list(atis_tr); rng_p0.shuffle(atis_tr_shuf)
# Ensure every intent class has >= 1 positive in the 2,500-row sample
atis_tr_p0_rows = atis_tr_shuf[:2500]
seen_c = {c for r in atis_tr_p0_rows for c in r["intents"]}
for r in atis_tr_shuf[2500:]:
    if len(seen_c) == len(atis_intents): break
    if any(c not in seen_c for c in r["intents"]):
        atis_tr_p0_rows.append(r); seen_c.update(r["intents"])
atis_tr_p0_items = [(r["tokens"], json.loads(factorized_slots_first_target(r))["slots"], [], None, r["id"]) for r in atis_tr_p0_rows]
atis_k3_p0_items = [(r["tokens"], canon_sl_map[r["id"]], [], None, r["id"]) for r in atis_k3]
tr_p0_s, _, _ = build_atis_seqs(atis_tr_p0_items, "pos0")
k3_p0_s, _, _ = build_atis_seqs(atis_k3_p0_items, "pos0")
Y_tr_ap0 = np.zeros((len(atis_tr_p0_rows), len(atis_intents)), dtype=int)
for i, r in enumerate(atis_tr_p0_rows):
    for c in r["intents"]: Y_tr_ap0[i, atis_i2i[c]] = 1
Y_k3_ap0 = np.zeros((len(atis_k3), len(atis_intents)), dtype=int)
for i, r in enumerate(atis_k3):
    for c in r["intents"]: Y_k3_ap0[i, atis_i2i[c]] = 1

for aname, ad in [("untuned", None), ("canonical", "canonical"), ("random_order", "random_order")]:
    Htr = ext_atis_layers(tr_p0_s, (24, 32), ad)
    Hte = ext_atis_layers(k3_p0_s, (24, 32), ad)
    atis_reconcile["pos0_hidden"][aname] = {}
    for l in (24, 32):
        mu, sd = Htr[l].mean(0, keepdims=True), Htr[l].std(0, keepdims=True) + 1e-6
        clf = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=400)).fit((Htr[l] - mu) / sd, Y_tr_ap0)
        sc = clf.decision_function((Hte[l] - mu) / sd)
        yp = (sc > 0.0).astype(int)
        ex3 = rec3 = 0.0
        for bi, r in enumerate(atis_k3):
            g = {atis_i2i[c] for c in r["intents"]}
            top3 = set(np.argsort(-sc[bi])[:3].tolist())
            ex3 += float(top3 == g); rec3 += len(top3 & g) / 3.0
        atis_reconcile["pos0_hidden"][aname][f"L{l}"] = {
            "mac_f1": round(100*float(f1_score(Y_k3_ap0, yp, average="macro", zero_division=0)), 2),
            "exact_3": round(100*ex3/len(atis_k3), 2),
            "rec_3": round(100*rec3/len(atis_k3), 2),
        }
    print(f"  [BlendATIS Pos-0 Hidden Probe {aname}] {atis_reconcile['pos0_hidden'][aname]}", flush=True)

results["part7d_reconcile"]["mixatis_blendatis"] = atis_reconcile

save_p = out_dir / "exp_p1_icml_causal_closure.json"
save_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\nCELL 7 (PAPER 1 ICML CAUSAL CLOSURE & RECONCILIATION) DONE in {(time.time()-t0)/60:.1f} min! Saved {save_p}", flush=True)
'''
pathlib.Path("/content/run_p1_icml_closure.py").write_text(SCRIPT, encoding="utf-8")
p = subprocess.Popen([sys.executable, "-u", "/content/run_p1_icml_closure.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"run_p1_icml_closure.py exited with code {rc}")
