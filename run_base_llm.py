"""run_base_llm.py -- cells A and B on the text-only language models behind the small VLMs (PREREG_MECHANISM.md fifty-first entry; POST HOC, EXPLORATORY; descriptive only).

Models: Qwen/Qwen2.5-3B, Qwen/Qwen2.5-3B-Instruct (language model of Qwen2.5-VL-3B), Qwen/Qwen2.5-1.5B, Qwen/Qwen2.5-1.5B-Instruct (language model of InternVL3-2B).
Prompts: NOT rewritten. final_round.clock_prompt("A" | "B", lead, n, h) over final_round.clock_keys() = the 432 keys (3 original lead-ins x N 1-12 x H 1-12).
Scoring: NOT rewritten. lw1.score(raw, n, h) = the F1 definition (the one analysis/claim_intervals.py uses for "hour first (final A - B)"): role errors over the 390 scored keys.
Decoding: fp16, greedy, repetition_penalty 1.0 (set explicitly: the Instruct generation configs ship 1.05), at most 32 new tokens, batch size 1, seed 0.
  Instruct models: tokenizer.apply_chat_template with the system message "You are a helpful assistant." (as in the VLM runs) + ONE user message + generation prompt.
  Base models: the raw prompt text, no template, no special tokens added.
Outputs (new files only): results/base_llm/base_llm_summary.csv (one row per model x cell), results/base_llm/base_llm_raw.csv (one row per model x cell x key),
  results/base_llm/base_llm_run_config.json.  Nothing under results/ that already exists is touched.
Columns of the summary: model, cell, parsed (of 432), minute_correct (of 432), whole_correct (of 432), role_errors (of 390 scored keys), full_swaps, one_way_copies, share_removed_B_vs_A, plus
  extras: role_errors_other_hour_slot (role errors whose hour slot is neither H nor N; role_errors = full_swaps + one_way_copies + role_errors_other_hour_slot), scored_keys, parsed_after_markdown_strip.
  full_swaps = lw1.score "swap" (role error AND hour slot = N mod 12); one_way_copies = role error AND hour slot = H mod 12 AND not a full swap (as analysis/error_split.py a_one_way_leak).
  share_removed_B_vs_A = 100 * (role_errors_A - role_errors_B) / role_errors_A, written on the B row.
usage:
  python run_base_llm.py --smoke                      # 3 keys per cell for every model, prints the rendered prompt and the raw replies, writes nothing
  python run_base_llm.py                              # all four models, both cells, 864 generations per model
  python run_base_llm.py --models Qwen/Qwen2.5-3B     # a subset (rows of the other models already in the summary are kept)
  python run_base_llm.py --selftest                   # CPU, no model: checks the scoring / table code on stub replies"""
import argparse
import datetime
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import final_round as FR
import lw1 as LW
from textnorm import normalize_reply

MODELS = ["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"]
CELLS = ["A", "B"]
MAX_NEW = 32
SYSTEM_PROMPT = "You are a helpful assistant."      # Instruct models: the system prompt of the VLM runs (the Qwen2.5 template default would be "You are Qwen, created by Alibaba Cloud. ...")
SEED = 0
DEVICE = "cuda:0"          # main() switches to "cpu" only for --smoke when there is no GPU (a code check, not a result)
ROOT = os.path.dirname(os.path.abspath(__file__))
SUMMARY_COLS = ["model", "cell", "parsed", "minute_correct", "whole_correct", "role_errors", "full_swaps", "one_way_copies", "share_removed_B_vs_A",
                "role_errors_other_hour_slot", "scored_keys", "parsed_after_markdown_strip"]


def is_instruct(model_id):
    return model_id.endswith("-Instruct")


def short_name(model_id):
    return model_id.split("/")[-1].lower()


# ------------------------------------------------------------------ scoring (reuses lw1.score; only adds the hour-slot split)
def label_row(raw, n, h):
    s = LW.score(raw, n, h)
    m = LW.TIME_RE.search(str(raw))
    hh, mm = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    m2 = LW.TIME_RE.search(normalize_reply(str(raw)))
    s["hh"], s["mm"] = hh, mm
    s["parsed_md"] = m2 is not None
    s["whole"] = bool(s["parsed"] and s["minute_ok"] and s["hour_ok"])
    s["one_way"] = bool(s["rb"] and not s["swap"] and s["hour_ok"])
    s["rb_other_hour"] = bool(s["rb"] and not s["swap"] and not s["hour_ok"])
    return s


def score_rows(rows):
    """rows: list of dicts with raw_output, position (N), hour (H). Returns the rows with label columns added."""
    out = []
    for r in rows:
        out.append({**r, **label_row(r["raw_output"], int(r["position"]), int(r["hour"]))})
    return out


def summarize(raw_df):
    """One row per model x cell from the per-key table."""
    rows = []
    for model, g in raw_df.groupby("model", sort=False):
        rb = {}
        for cell in CELLS:
            x = g[g.cell == cell]
            if len(x) == 0:
                continue
            assert len(x) == 432 and x.groupby(["lead_in_id", "position", "hour"]).ngroups == 432, (model, cell, len(x))
            assert int(x.scored.sum()) == 390, (model, cell, int(x.scored.sum()))
            rb[cell] = int(x.rb.sum())
            rows.append({"model": model, "cell": cell, "parsed": int(x.parsed.sum()), "minute_correct": int(x.minute_ok.sum()), "whole_correct": int(x.whole.sum()),
                         "role_errors": rb[cell], "full_swaps": int(x.swap.sum()), "one_way_copies": int(x.one_way.sum()), "share_removed_B_vs_A": np.nan,
                         "role_errors_other_hour_slot": int(x.rb_other_hour.sum()), "scored_keys": int(x.scored.sum()), "parsed_after_markdown_strip": int(x.parsed_md.sum())})
        if "A" in rb and "B" in rb:
            for r in rows:
                if r["model"] == model and r["cell"] == "B":
                    r["share_removed_B_vs_A"] = round(100 * (rb["A"] - rb["B"]) / rb["A"], 1) if rb["A"] > 0 else np.nan
    return pd.DataFrame(rows, columns=SUMMARY_COLS)


# ------------------------------------------------------------------ model loading and generation
def load(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    dt = torch.float16 if DEVICE != "cpu" else torch.float32          # fp32 on CPU is for --smoke only
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt)
    except TypeError:                                                  # older transformers: the argument is called torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt)
    model = model.to(DEVICE).eval()
    return tok, model


def build_text(tok, model_id, prompt):
    """Instruct: chat template (system "You are a helpful assistant." + one user message, add_generation_prompt); base: the raw prompt."""
    if is_instruct(model_id):
        return tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return prompt


def make_generate(tok, model, model_id):
    import torch
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def gen(prompt):
        text = build_text(tok, model_id, prompt)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(DEVICE)        # the chat template already contains every special token; base: none wanted
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None, pad_token_id=pad)
        new = out[0][enc["input_ids"].shape[1]:]
        eos_ids = {tok.eos_token_id, pad} | set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list) else [model.generation_config.eos_token_id])
        return tok.decode(new, skip_special_tokens=True).strip(), int(len(new)), bool(any(int(t) in eos_ids for t in new))
    return gen, text_for_log(tok, model_id)


def text_for_log(tok, model_id):
    k = FR.clock_keys()[0]
    return build_text(tok, model_id, FR.clock_prompt("A", *k))


def finite_check(tok, model, model_id):
    import torch
    enc = tok(build_text(tok, model_id, FR.clock_prompt("A", *FR.clock_keys()[0])), return_tensors="pt", add_special_tokens=False).to(DEVICE)
    with torch.inference_mode():
        lg = model(**enc).logits[0, -1].float()
    return bool(torch.isfinite(lg).all())


def run_model(model_id, gen, keys, label=""):
    from tqdm import tqdm
    rows = []
    for cell in CELLS:
        for lead, n, h in tqdm(keys, desc=f"{short_name(model_id)} cell {cell}", mininterval=60):
            p = FR.clock_prompt(cell, lead, n, h)
            raw, n_new, hit_eos = gen(p)
            rows.append({"model": short_name(model_id), "model_id": model_id, "kind": "instruct" if is_instruct(model_id) else "base", "cell": cell, "lead_in_id": lead, "position": n, "hour": h,
                         "minute_given": FR.minute_of(n), "prompt": p, "raw_output": raw, "n_new_tokens": n_new, "hit_eos": hit_eos})
    return score_rows(rows)


# ------------------------------------------------------------------ self-test (no model)
def selftest():
    keys = FR.clock_keys()
    assert len(keys) == 432 and FR.check_prompts()
    rows = []
    # stub 1: always the right minute and hour; stub 2: hour number written into the minute slot, hour slot kept (one-way copy); stub 3: full swap; stub 4: no time at all
    for cell in CELLS:
        for lead, n, h in keys:
            truth = (n % 12) * 5
            rows.append({"model": "stub_ok", "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "raw_output": f"{h:02d}:{truth:02d}"})
            rows.append({"model": "stub_oneway", "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "raw_output": f"{h:02d}:{(h % 12) * 5:02d}"})
            rows.append({"model": "stub_swap", "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "raw_output": f"{n % 12:02d}:{(h % 12) * 5:02d}"})
            rows.append({"model": "stub_none", "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "raw_output": "I cannot tell."})
    df = pd.DataFrame(score_rows(rows))
    s = summarize(df).set_index(["model", "cell"])
    assert s.loc[("stub_ok", "A")].role_errors == 0 and s.loc[("stub_ok", "A")].minute_correct == 432 and s.loc[("stub_ok", "A")].whole_correct == 432
    assert s.loc[("stub_none", "A")].parsed == 0 and s.loc[("stub_none", "A")].role_errors == 0
    ow, sw = s.loc[("stub_oneway", "A")], s.loc[("stub_swap", "A")]
    assert ow.role_errors == 390 and ow.one_way_copies == 390 and ow.full_swaps == 0 and ow.role_errors_other_hour_slot == 0, ow.to_dict()
    assert sw.role_errors == 390 and sw.full_swaps == 390 and sw.one_way_copies == 0 and sw.role_errors_other_hour_slot == 0, sw.to_dict()
    assert ow.scored_keys == 390
    # share removed: in cell B of stub_oneway, give the correct answer for exactly half (195) of the role-error keys
    raw = df[["model", "cell", "lead_in_id", "position", "hour", "raw_output"]].copy()
    b = df[(df.model == "stub_oneway") & (df.cell == "B") & df.rb]
    for i in b.index[:195]:
        raw.loc[i, "raw_output"] = f"{int(raw.loc[i, 'hour']):02d}:{(int(raw.loc[i, 'position']) % 12) * 5:02d}"
    s2 = summarize(pd.DataFrame(score_rows(raw.to_dict("records")))).set_index(["model", "cell"])
    assert s2.loc[("stub_oneway", "B")].role_errors == 195 and s2.loc[("stub_oneway", "B")].share_removed_B_vs_A == 50.0, s2.loc["stub_oneway"].to_dict()
    assert s2.loc[("stub_swap", "B")].share_removed_B_vs_A == 0.0 and np.isnan(s2.loc[("stub_none", "B")].share_removed_B_vs_A)
    print(s2.to_string())
    print("selftest OK")


# ------------------------------------------------------------------ main
def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "base_llm"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import torch
    from transformers import set_seed
    global DEVICE
    if not torch.cuda.is_available():
        assert a.smoke, "no CUDA device (Kaggle: Settings -> Accelerator -> GPU T4). Only --smoke may run on CPU (fp32, a code check only)."
        DEVICE = "cpu"
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    keys = FR.clock_keys()
    assert len(keys) == 432 and FR.check_prompts() and LW.TIME_RE.pattern
    if not a.smoke:
        os.makedirs(a.out_dir, exist_ok=True)
    paths = {k: os.path.join(a.out_dir, v) for k, v in (("raw", "base_llm_raw.csv"), ("summary", "base_llm_summary.csv"), ("cfg", "base_llm_run_config.json"))}
    cfg = {"script": "run_base_llm.py", "prereg": "PREREG_MECHANISM.md fifty-first entry", "models": models, "cells": CELLS, "n_keys": len(keys), "max_new_tokens": MAX_NEW, "dtype": "float16" if DEVICE != "cpu" else "float32 (CPU smoke)", "decoding": "greedy, repetition_penalty 1.0, batch size 1",
           "seed": SEED, "versions": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if DEVICE != "cpu" else None}, "code_sha256_16": {f: sha(os.path.join(ROOT, f)) for f in ("run_base_llm.py", "final_round.py", "lw1.py", "conversion_test.py", "text_only_v2.py", "textnorm.py")},
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "per_model": {}}
    import transformers
    cfg["versions"]["transformers"] = transformers.__version__
    prev_raw = pd.read_csv(paths["raw"], keep_default_na=False) if (os.path.exists(paths["raw"]) and not a.smoke) else None
    t0 = time.time()
    for model_id in models:
        set_seed(SEED)
        print(f"\n=== {model_id} ===", flush=True)
        tok, model = load(model_id)
        info = {"kind": "instruct" if is_instruct(model_id) else "base", "finite_logits": finite_check(tok, model, model_id)}
        assert info["finite_logits"], f"{model_id}: non-finite logits in fp16"
        gen, rendered = make_generate(tok, model, model_id)
        info["rendered_prompt_first_key_cell_A"] = rendered
        info["generation_config_eos"] = str(model.generation_config.eos_token_id)
        ks = [keys[i] for i in (0, 137, 275)] if a.smoke else keys
        t1 = time.time()
        rows = run_model(model_id, gen, ks)
        info["seconds"] = round(time.time() - t1, 1)
        if a.smoke:
            print("rendered prompt (first key, cell A):\n" + rendered + "\n---")
            for r in rows:
                print(f"{r['cell']} N={r['position']:>2} H={r['hour']:>2}  parsed={r['parsed']}  raw={r['raw_output']!r}")
        else:
            df = pd.DataFrame(rows)
            prev_raw = df if prev_raw is None else pd.concat([prev_raw[prev_raw.model != short_name(model_id)], df], ignore_index=True)
            prev_raw.to_csv(paths["raw"], index=False)
            summ = summarize(prev_raw)
            summ.to_csv(paths["summary"], index=False)
            cfg["per_model"][model_id] = info
            cfg["seconds"] = round(time.time() - t0, 1)
            json.dump(cfg, open(paths["cfg"], "w"), indent=1)
            print(summ[summ.model == short_name(model_id)].to_string(index=False), flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    if not a.smoke:
        print("\n=== SUMMARY (all models) ===")
        print(pd.read_csv(paths["summary"]).to_string(index=False))
        print(f"\nwrote {paths['summary']}, {paths['raw']}, {paths['cfg']}")


if __name__ == "__main__":
    main()
