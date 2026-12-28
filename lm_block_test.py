"""lm_block_test.py -- SO4: attention block on the text-only language models behind Qwen2.5-VL-3B (PREREG_MECHANISM.md fifty-sixth entry; PRE-RUN; EXPLORATORY).

Models: Qwen/Qwen2.5-3B-Instruct (primary), Qwen/Qwen2.5-3B (secondary). fp16, greedy, prompts = cell A on the original 432 keys, chat template / raw prompt and scoring as run_base_llm.py.
Block code: mech_lib (hook, no-KV-cache greedy loop, 24 new tokens). Cells: intact, H_all, rand_all (random question tokens, E3d draw), H_win (layers 24-27), rand_win (same window, LW1 draw), N_all.
Gates before the blocked cells: (1) an empty block changes no log-probability; (2) the hook modifies the mask on all 36 layers; (3) intact replies have the same first HH:MM as the stored
base-LLM replies (results/base_llm/base_llm_raw.csv) on >= 95% of the 432 keys. A failed gate stops that model.
Rules (per model; --analyze):
  all layers (as E3d): leaks down >= 30% relative AND minute accuracy up >= 4 points, both 95% cluster intervals excluding 0, AND |rand_all accuracy change| < 2 points.
  window (as LW1): RB_intact - RB_win >= 0.5 x (RB_intact - RB_all); minute accuracy H_win - rand_win with a 95% key-bootstrap interval above 0; |rand_win - intact| <= 2.0 points.
    Not evaluable (as LW1): parse < 80% in intact / H_all / H_win / rand_win, RB_intact < 20, or RB_intact - RB_all < 10.
usage:
  python lm_block_test.py --model_id <id> [--out_dir results/so4_lm_block] [--stored results/base_llm/base_llm_raw.csv]
  python lm_block_test.py --analyze [--out_dir results/so4_lm_block]"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np

import final_round as FR
import lw1 as LW
import mech_e3 as E3
import mech_lib as ML
import run_base_llm as BL

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B"]
ROLES = {"qwen2.5-3b-instruct": "primary", "qwen2.5-3b": "secondary"}
N_LAYERS = 36
WINDOW = (24, 28)                       # the window already fixed for Qwen2.5-VL-3B (lw1.WINDOWS); not re-chosen
MAX_NEW = 24
CELLS = ["intact", "H_all", "rand_all", "H_win", "rand_win", "N_all"]
MATCH_MIN = 0.95
OUT_DEFAULT = os.path.join("results", "so4_lm_block")
STORED_DEFAULT = os.path.join("results", "base_llm", "base_llm_raw.csv")
CODE_FILES = ["lm_block_test.py", "mech_lib.py", "mech_e3.py", "lw1.py", "run_base_llm.py", "final_round.py", "conversion_test.py", "text_only_v2.py", "textnorm.py"]
assert WINDOW == LW.WINDOWS["qwen2.5-vl-3b"] and MAX_NEW == LW.MAX_NEW


# ---------------------------------------------------------------- the text-only model behind the adapter interface that mech_lib expects
class _Processor:
    """apply_chat_template ignores the multimodal message shape and renders exactly what run_base_llm.py sends (system + user for Instruct, the raw prompt for base)."""

    def __init__(self, tok, model_id):
        self.tokenizer, self.model_id = tok, model_id

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return BL.build_text(self.tokenizer, self.model_id, messages[0]["content"][0]["text"])


class LMAdapter:
    def __init__(self, model, tok, model_id):
        self.model, self.model_id, self.short_name = model, model_id, BL.short_name(model_id)
        self.processor = _Processor(tok, model_id)

    def build_inputs(self, image, prompt):
        assert image is None
        text = BL.build_text(self.processor.tokenizer, self.model_id, prompt)
        return dict(self.processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device))

    def decoder_layers(self):
        return self.model.model.layers


def load_adapter(model_id):
    import torch
    BL.DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = BL.load(model_id)          # fp16 on GPU, exactly as run_base_llm.py
    return LMAdapter(model, tok, model_id)


# ---------------------------------------------------------------- keys, prompts, positions
def keys():
    return FR.clock_keys()


def prompt_of(lead, n, h):
    return FR.clock_prompt("A", lead, n, h)


def key_positions(cell, spans, lead, n, h):
    if cell == "intact":
        return None
    if cell in ("H_all", "H_win"):
        return list(spans["H"])
    if cell == "N_all":
        return list(spans["N"])
    if cell == "rand_all":
        return E3.rand_positions(spans, len(spans["H"]), hash((lead, n, h)) % (2 ** 31))      # the E3d random_all draw
    return LW.rand_positions(spans, len(spans["H"]), lead, n, h)                             # the LW1 rand_win draw


def layers_of(cell, n_layers):
    return None if cell == "intact" else (WINDOW if cell in ("H_win", "rand_win") else (0, n_layers))


# ---------------------------------------------------------------- gates
def block_gate(adapter, sel):
    """(1) an empty block changes nothing; (2) the hook modifies the mask on every layer. Teacher-forced on the prompts in sel."""
    import torch
    L = len(adapter.decoder_layers())
    st = ML.BlockState()
    empty_diff, calls = 0.0, []
    for k in sel:
        tp = ML.TextPrompt(adapter, prompt_of(*k))
        with ML.eager_attention(adapter):
            base = torch.log_softmax(ML.forward_logits(adapter, tp.ids)[0, -1].float().cpu(), -1)
        st.q_start, st.key_pos, st.calls = tp.P - 1, torch.zeros(0, dtype=torch.long), 0
        with ML.block_attention(adapter, (0, L), st):
            x = torch.log_softmax(ML.forward_logits(adapter, tp.ids)[0, -1].float().cpu(), -1)
        empty_diff = max(empty_diff, float((x - base).abs().max()))
        st.q_start, st.key_pos, st.calls = tp.P - 1, torch.as_tensor(tp.spans["H"], dtype=torch.long), 0
        with ML.block_attention(adapter, (0, L), st):
            ML.forward_logits(adapter, tp.ids)
        calls.append(int(st.calls))
    st.q_start = st.key_pos = None
    ok = bool(empty_diff < 1e-3 and L == N_LAYERS and all(c == N_LAYERS for c in calls))
    return ok, {"empty_block_max_diff_nats": empty_diff, "n_layers": L, "hook_calls_per_forward": sorted(set(calls)), "keys": len(sel)}


def first_hhmm(raw):
    m = LW.TIME_RE.search(str(raw))
    return (int(m.group(1)), int(m.group(2))) if m else None


def replication_gate(rows, stored_path, short):
    """rows: intact rows of this run. Match = same first HH:MM as the stored cell A reply of run_base_llm.py (or neither has one)."""
    import pandas as pd
    d = pd.read_csv(stored_path, keep_default_na=False)
    d = d[(d.model == short) & (d.cell == "A")]
    ref = {(int(r.lead_in_id), int(r.position), int(r.hour)): r.raw_output for r in d.itertuples()}
    assert len(ref) == 432, f"stored cell A of {short}: {len(ref)} keys"
    n = sum(first_hhmm(r["raw"]) == first_hhmm(ref[(r["lead"], r["N"], r["H"])]) for r in rows)
    return bool(n >= MATCH_MIN * 432 and len(rows) == 432), {"matched": int(n), "of": len(rows), "need": f">= {MATCH_MIN:.0%}"}


# ---------------------------------------------------------------- run
def run(model_id, out_dir, stored_path, adapter=None, key_list=None):
    import pandas as pd
    assert FR.check_prompts()
    if adapter is None:
        from transformers import set_seed
        set_seed(0)
        adapter = load_adapter(model_id)
    ks = key_list or keys()
    L = len(adapter.decoder_layers())
    out = os.path.join(out_dir, adapter.short_name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    tps = {}
    for k in ks:
        tp = ML.TextPrompt(adapter, prompt_of(*k))
        assert tp.spans and tp.spans["H"] and tp.spans["N"], f"spans not found for {k}"
        for cell in ("rand_all", "rand_win"):
            rp = key_positions(cell, tp.spans, *k)
            assert rp is not None and set(rp) <= set(tp.spans["question"]) and not set(rp) & (set(tp.spans["H"]) | set(tp.spans["N"])), f"random positions invalid for {k}"
        tps[k] = tp
    cfg = {"script": "lm_block_test.py", "model": adapter.short_name, "model_id": model_id, "role": ROLES.get(adapter.short_name), "n_layers": L, "window": list(WINDOW), "max_new_tokens": MAX_NEW,
           "cells": CELLS, "n_keys": len(ks), "model_dtype": str(getattr(adapter.model, "dtype", None)), "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "code_sha256_16": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16] for f in CODE_FILES if os.path.exists(os.path.join(ROOT, f))}}
    save = lambda: json.dump(cfg, open(os.path.join(out, "lm_block_run_config.json"), "w"), indent=1)
    ok, info = block_gate(adapter, ks[:: max(1, len(ks) // 6)][:6])
    cfg["gate_block"] = {"pass": ok, **info}
    print(f"BLOCK GATE: {info} -> {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        save()
        sys.exit("SO4 BLOCK GATE FAILED: no cells are run for this model")
    st = ML.BlockState()
    rows = []
    for cell in CELLS:
        rng_layers = layers_of(cell, L)
        manager = ML.block_attention(adapter, rng_layers, st) if rng_layers else ML.eager_attention(adapter)
        with manager:
            for k in ks:
                tp = tps[k]
                kp = key_positions(cell, tp.spans, *k)
                raw = ML.greedy_generate_blocked(adapter, tp.ids, st, key_pos=kp, max_new=MAX_NEW)
                rows.append({"model": adapter.short_name, "cell": cell, "start": rng_layers[0] if rng_layers else -1, "end": rng_layers[1] if rng_layers else -1,
                             "lead": k[0], "N": k[1], "H": k[2], "key_pos": json.dumps(kp) if kp is not None else "", "raw": raw})
        pd.DataFrame(rows).to_csv(os.path.join(out, "lm_block.csv"), index=False)
        print(f"  cell {cell}: done, elapsed {time.time() - t0:.0f}s", flush=True)
        if cell == "intact":
            ok, info = replication_gate(rows, stored_path, adapter.short_name)
            cfg["gate_replication"] = {"pass": ok, **info}
            print(f"REPLICATION GATE: {info} -> {'PASS' if ok else 'FAIL'}", flush=True)
            save()
            if not ok:
                sys.exit("SO4 REPLICATION GATE FAILED: no blocked cells are run for this model")
    cfg["seconds"] = round(time.time() - t0, 1)
    save()


# ---------------------------------------------------------------- analysis (CPU)
def label(d):
    s = [LW.score(r.raw, int(r.N), int(r.H)) for r in d.itertuples()]
    for k in ("parsed", "scored", "rb", "minute_ok", "swap", "hour_ok"):
        d[k] = [x[k] for x in s]
    lab = [ML.label_answer(str(r.raw), int(r.H), (int(r.N) % 12) * 5)[0] for r in d.itertuples()]
    d["leak"] = [x == "leak" for x in lab]
    d["correct"] = [x == "correct" for x in lab]
    return d


def key_boot(v, n_boot=10000, seed=0):
    """As analysis/analyze_LW1.py."""
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def rule_all(w):
    """E3d rule. w: {cell: DataFrame indexed by (lead, N, H)}."""
    i, h, r = w["intact"], w["H_all"].loc[w["intact"].index], w["rand_all"].loc[w["intact"].index]
    cl = np.asarray([k[1] * 100 + k[2] for k in i.index])
    leak0, leak1 = int(i.leak.sum()), int(h.leak.sum())
    acc, lo, hi = ML.cluster_bootstrap_ci(h.correct.values.astype(float) - i.correct.values.astype(float), cl)
    lk, llo, lhi = ML.cluster_bootstrap_ci(h.leak.values.astype(float) - i.leak.values.astype(float), cl)
    rand = 100 * float(r.correct.values.astype(float).mean() - i.correct.values.astype(float).mean())
    rel = (leak0 - leak1) / max(1, leak0)
    ok = bool(rel >= 0.30 and 100 * acc >= 4 and lo > 0 and lhi < 0 and abs(rand) < 2)
    return ok, {"leak_intact": leak0, "leak_blocked": leak1, "leak_rel_drop": rel, "leak_ci_points": [100 * llo, 100 * lhi], "acc_diff_points": 100 * acc,
                "acc_ci_points": [100 * lo, 100 * hi], "random_acc_diff_points": rand}


def rule_window(w):
    """LW1 rule."""
    cells = ["intact", "H_all", "H_win", "rand_win"]
    rb = {c: int(w[c].rb.sum()) for c in cells}
    reasons = [f"parse < 80% in {c}" for c in cells if w[c].parsed.mean() < 0.80]
    if rb["intact"] < 20:
        reasons.append(f"RB_intact {rb['intact']} < 20")
    if rb["intact"] - rb["H_all"] < 10:
        reasons.append(f"RB_intact - RB_all = {rb['intact'] - rb['H_all']} < 10")
    idx = w["intact"].index
    mb, lo, hi = key_boot(w["H_win"].loc[idx].minute_ok.values.astype(float) - w["rand_win"].loc[idx].minute_ok.values.astype(float))
    cdiff = 100 * float(w["rand_win"].minute_ok.mean() - w["intact"].minute_ok.mean())
    a = (rb["intact"] - rb["H_win"]) >= 0.5 * (rb["intact"] - rb["H_all"])
    info = {"rb": rb, "removed_window": rb["intact"] - rb["H_win"], "half_of_all": 0.5 * (rb["intact"] - rb["H_all"]), "win_minus_rand_points": [100 * mb, 100 * lo, 100 * hi], "rand_minus_intact_points": cdiff}
    if reasons:
        return "not evaluable", {**info, "why": reasons}
    return ("supported" if a and lo > 0 and abs(cdiff) <= 2.0 else "not supported"), {**info, "a": bool(a), "b": bool(lo > 0), "c": bool(abs(cdiff) <= 2.0)}


def analyze(out_dir):
    import pandas as pd
    lines = ["=== SO4: attention block on the text-only language models (exploratory) ==="]
    srows = []
    for model_id in MODELS:
        short = BL.short_name(model_id)
        base = os.path.join(out_dir, short)
        cp, rp = os.path.join(base, "lm_block_run_config.json"), os.path.join(base, "lm_block.csv")
        lines.append(f"\n{short} ({ROLES[short]}):")
        cfg = json.load(open(cp)) if os.path.exists(cp) else {}
        gb, gr = cfg.get("gate_block"), cfg.get("gate_replication")
        if not (gb and gb["pass"] and gr and gr["pass"]) or not os.path.exists(rp):
            lines.append(f"  NOT EVALUABLE: not run or a gate failed (block gate {gb}, replication gate {gr})")
            continue
        d = label(pd.read_csv(rp, keep_default_na=False))
        w = {c: d[d.cell == c].set_index(["lead", "N", "H"]).sort_index() for c in CELLS}
        if any(len(w[c]) != 432 for c in CELLS):
            lines.append(f"  NOT EVALUABLE: incomplete cells { {c: len(w[c]) for c in CELLS} }")
            continue
        lines.append(f"  gates: empty block max diff {gb['empty_block_max_diff_nats']:.1e}; hook calls per forward {gb['hook_calls_per_forward']}; intact vs stored {gr['matched']}/{gr['of']}")
        for c in CELLS:
            x = w[c]
            row = {"model": short, "cell": c, "parsed": int(x.parsed.sum()), "role_errors": int(x.rb.sum()), "full_swaps": int(x.swap.sum()), "leaks": int(x.leak.sum()),
                   "minute_correct": int(x.minute_ok.sum()), "hour_correct": int(x.hour_ok.sum())}
            srows.append(row)
            lines.append("  {cell:<9} parsed {parsed}/432  role errors {role_errors} (swaps {full_swaps})  leaks {leaks}  minute correct {minute_correct}  hour correct {hour_correct}".format(**row))
        ok, i = rule_all(w)
        lines.append(f"  ALL LAYERS (E3d rule): leaks {i['leak_intact']} -> {i['leak_blocked']} ({100 * i['leak_rel_drop']:.1f}% down), CI of the change [{i['leak_ci_points'][0]:+.1f}, {i['leak_ci_points'][1]:+.1f}] points; "
                     f"minute accuracy {i['acc_diff_points']:+.1f} [{i['acc_ci_points'][0]:+.1f}, {i['acc_ci_points'][1]:+.1f}]; random control {i['random_acc_diff_points']:+.1f} -> {'SUPPORTED' if ok else 'NOT SUPPORTED'}")
        v, i = rule_window(w)
        m, lo, hi = i["win_minus_rand_points"]
        lines.append(f"  WINDOW {list(WINDOW)} (LW1 rule): removes {i['removed_window']} role errors vs half of all-layer {i['half_of_all']:.1f}; minute accuracy window - random {m:+.1f} [{lo:+.1f}, {hi:+.1f}]; "
                     f"random - intact {i['rand_minus_intact_points']:+.1f} -> {v.upper()}" + (f" ({i['why']})" if "why" in i else ""))
        n = w["N_all"]
        lines.append(f"  REVERSE (N) block, no rule: minute correct {int(w['intact'].minute_ok.sum())} -> {int(n.minute_ok.sum())} of 432")
    os.makedirs(out_dir, exist_ok=True)
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(out_dir, "so4_summary.csv"), index=False)
    open(os.path.join(out_dir, "so4_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None, choices=MODELS)
    ap.add_argument("--out_dir", default=OUT_DEFAULT)
    ap.add_argument("--stored", default=STORED_DEFAULT)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out_dir)
    else:
        run(a.model_id, a.out_dir, a.stored)
