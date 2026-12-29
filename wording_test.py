"""wording_test.py -- SO7: which words of the cell A sentence make the role error common? (PREREG_MECHANISM.md fifty-ninth entry; PRE-RUN; EXPLORATORY; text only). Copy of paraphrase_test.py with other cells and another rule.

Three small VLMs, dtypes as SO5 (Qwen fp16 rp 1.0, InternVL3-2B bf16, Gemma bf16), greedy, 32 new tokens, batch size 1, no lead-in: 144 keys (N, H) per cell, 130 scored.
Six wordings, each minute first ("m") and hour first ("h"), followed by the unchanged final question: A (re-run; Ah is cell B), W1 (no long/short), W2 (no "the number"), W3 ("points to"),
P1 (re-run of SO5 P1), P1N (P1 plus "the number").
Role error = lw1.score "rb".
"Number phrase" account, per model, on minute-first role errors: RB(W2m) <= 50% of RB(Am) AND RB(P1Nm) >= 50% of RB(Am).
Not interpretable: parse < 80% in Am, W2m or P1Nm, or RB(Am) < 20. Overall: holds if >= 2 of 3 models support it; not interpretable if fewer than 2 models can be interpreted; otherwise not shown.
usage:
  python wording_test.py --model_id <hf id> --adapter <name> [--out_dir results/so7_wording]
  python wording_test.py --analyze [--out_dir results/so7_wording] [--stored_dir results/final] [--so5_dir results/so5_paraphrase]"""
import argparse
import datetime
import hashlib
import json
import os
import time

import final_round as FR
import lw1 as LW
import slot_order as SO
from text_only_v2 import LEAD_INS

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = SO.MODELS
MAX_NEW = 32
PARSE_VALID, MIN_A_RB, W2_MAX, P1N_MIN, MODEL_MIN = 0.80, 20, 0.5, 0.5, 2
OUT_DEFAULT = os.path.join("results", "so7_wording")
SO5_DEFAULT = os.path.join("results", "so5_paraphrase")
CODE_FILES = ["wording_test.py", "slot_order.py", "final_round.py", "lw1.py", "conversion_test.py", "order_generality.py", "text_only_v2.py", "textnorm.py", "adapters.py"]
TEMPLATES = {
    "Am": "The long minute hand is pointing at the number {N}, and the short hour hand is pointing at the number {H}.",
    "Ah": "The short hour hand is pointing at the number {H}, and the long minute hand is pointing at the number {N}.",
    "W1m": "The minute hand is pointing at the number {N}, and the hour hand is pointing at the number {H}.",
    "W1h": "The hour hand is pointing at the number {H}, and the minute hand is pointing at the number {N}.",
    "W2m": "The long minute hand is pointing at {N}, and the short hour hand is pointing at {H}.",
    "W2h": "The short hour hand is pointing at {H}, and the long minute hand is pointing at {N}.",
    "W3m": "The long minute hand points to the number {N}, and the short hour hand points to the number {H}.",
    "W3h": "The short hour hand points to the number {H}, and the long minute hand points to the number {N}.",
    "P1m": "The minute hand points to {N} and the hour hand points to {H}.",
    "P1h": "The hour hand points to {H} and the minute hand points to {N}.",
    "P1Nm": "The minute hand points to the number {N} and the hour hand points to the number {H}.",
    "P1Nh": "The hour hand points to the number {H} and the minute hand points to the number {N}.",
}
WORDINGS = ["A", "W1", "W2", "W3", "P1", "P1N"]
CELLS = [w + o for w in WORDINGS for o in "mh"]


def keys():
    return [k for k in FR.clock_keys() if k[0] == 0]


def prompt_of(cell, n, h):
    return TEMPLATES[cell].format(N=n, H=h) + " " + FR.Q_TAIL


def check_prompts():
    assert LEAD_INS[0] == "" and len(keys()) == 144 and len({(n, h) for _, n, h in keys()}) == 144
    assert CELLS == list(TEMPLATES)
    for _, n, h in keys():
        a = prompt_of("Am", n, h)
        assert a == FR.clock_prompt("A", 0, n, h) and prompt_of("Ah", n, h) == FR.clock_prompt("B", 0, n, h)
        # each variant is exactly one edit of its base wording, in both orders
        for o in "mh":
            base, p1 = prompt_of("A" + o, n, h), prompt_of("P1" + o, n, h)
            assert prompt_of("W1" + o, n, h) == base.replace("long ", "").replace("short ", "")
            assert prompt_of("W2" + o, n, h) == base.replace("at the number ", "at ")
            assert prompt_of("W3" + o, n, h) == base.replace("is pointing at", "points to")
            assert prompt_of("P1N" + o, n, h) == p1.replace("points to ", "points to the number ")
        for c in CELLS:
            assert prompt_of(c, n, h).endswith(". " + FR.Q_TAIL)
    return True


# ---------------------------------------------------------------- rule
def model_result(c):
    """c: {cell: (parsed of 144, role errors)} for Am, W2m, P1Nm. -> 'supports' / 'does_not_support' / 'not_interpretable'."""
    if any(c[k][0] / 144 < PARSE_VALID for k in ("Am", "W2m", "P1Nm")) or c["Am"][1] < MIN_A_RB:
        return "not_interpretable"
    a = c["Am"][1]
    return "supports" if c["W2m"][1] <= W2_MAX * a and c["P1Nm"][1] >= P1N_MIN * a else "does_not_support"


def overall(per_model):
    if sum(v != "not_interpretable" for v in per_model.values()) < MODEL_MIN:
        return "NOT INTERPRETABLE (fewer than 2 models can be interpreted)"
    return "NUMBER PHRASE ACCOUNT HOLDS" if sum(v == "supports" for v in per_model.values()) >= MODEL_MIN else "NOT SHOWN"


# ---------------------------------------------------------------- run
def run(model_id, adapter_name, out_dir):
    import pandas as pd
    from tqdm import tqdm
    from transformers import set_seed
    from adapters import get_adapter, output_dir_for
    set_seed(0)
    assert check_prompts() and FR.check_prompts()
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    out = output_dir_for(out_dir, adapter)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg = {"script": "wording_test.py", "model": adapter.short_name, "model_id": model_id, "cells": CELLS, "n_keys": 144, "max_new_tokens": MAX_NEW,
           "model_dtype": str(getattr(getattr(adapter, "model", None), "dtype", None)), "env": {e: os.environ.get(e) for e in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "templates": TEMPLATES, "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "code_sha256_16": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16] for f in CODE_FILES if os.path.exists(os.path.join(ROOT, f))}}
    rows = []
    for cell in CELLS:
        for _, n, h in tqdm(keys(), desc=f"{cell} [{adapter.short_name}]", mininterval=60):
            p = prompt_of(cell, n, h)
            raw = adapter.generate_answer(adapter.build_inputs(None, p), max_new_tokens=MAX_NEW)
            rows.append({"model": adapter.short_name, "cell": cell, "lead_in_id": 0, "position": n, "hour": h, "prompt": p, "raw_output": raw})
        pd.DataFrame(rows).to_csv(os.path.join(out, "wording.csv"), index=False)
        print(f"wrote wording.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out, "wording_run_config.json"), "w"), indent=1)


# ---------------------------------------------------------------- analysis (CPU)
def cell_counts(d):
    s = [LW.score(r.raw_output, int(r.position), int(r.hour)) for r in d.itertuples()]
    return {"parsed": sum(x["parsed"] for x in s), "scored": sum(x["scored"] for x in s), "role_errors": sum(x["rb"] for x in s), "full_swaps": sum(x["swap"] for x in s),
            "minute_correct": sum(x["minute_ok"] for x in s)}


def stored_identical(d, path, cell):
    """Replies of d that are string-identical to the rows of `cell` (no lead-in) in the stored csv at path; None if the file is not there."""
    import pandas as pd
    if not os.path.exists(path):
        return None
    s = pd.read_csv(path, keep_default_na=False)
    s = s[(s.cell == cell) & (s.lead_in_id == 0)]
    ref = {(int(r.position), int(r.hour)): str(r.raw_output) for r in s.itertuples()}
    return sum(ref.get((int(r.position), int(r.hour))) == str(r.raw_output) for r in d.itertuples())


def analyze(out_dir, stored_dir=os.path.join("results", "final"), so5_dir=SO5_DEFAULT):
    import pandas as pd
    lines = ["=== SO7: which words make the role error common? (exploratory; no lead-in; 144 keys per cell, role errors of 130 scored) ===",
             "This does not change the SO5 verdict (not shown to be robust to wording)."]
    srows, per = [], {}
    for m in MODELS:
        p = os.path.join(out_dir, m, "wording.csv")
        lines.append(f"\n{m}:")
        d = pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else None
        if d is None or any(len(d[d.cell == c]) != 144 for c in CELLS):
            per[m] = "not_interpretable"
            lines.append("  not run or incomplete -> NOT INTERPRETABLE")
            continue
        c = {cell: cell_counts(d[d.cell == cell]) for cell in CELLS}
        stored = {"Am": (os.path.join(stored_dir, m, "final_clock.csv"), "A"), "Ah": (os.path.join(stored_dir, m, "final_clock.csv"), "B"),
                  "P1m": (os.path.join(so5_dir, m, "paraphrase.csv"), "P1m"), "P1h": (os.path.join(so5_dir, m, "paraphrase.csv"), "P1h")}
        for cell in CELLS:
            ident = stored_identical(d[d.cell == cell], *stored[cell]) if cell in stored else None
            srows.append({"model": m, "cell": cell, **c[cell], "identical_to_stored": ident})
            lines.append(f"  {cell:<5} parsed {c[cell]['parsed']}/144  role errors {c[cell]['role_errors']}/{c[cell]['scored']}  full swaps {c[cell]['full_swaps']}  minute correct {c[cell]['minute_correct']}"
                         + (f"  | identical to stored {ident if ident is not None else 'stored file not found'}/144" if cell in stored else ""))
        a = c["Am"]["role_errors"]
        pct = lambda k: f"{100 * c[k]['role_errors'] / a:.1f}%" if a else "n/a"
        per[m] = model_result({k: (c[k]["parsed"], c[k]["role_errors"]) for k in ("Am", "W2m", "P1Nm")})
        lines.append(f"  rule, minute first: W2 {c['W2m']['role_errors']} = {pct('W2m')} of A {a} (needs <= 50%); P1N {c['P1Nm']['role_errors']} = {pct('P1Nm')} of A (needs >= 50%)  -> model {per[m]}")
        lines.append(f"  no rule, minute first as a share of A: W1 {pct('W1m')}, W3 {pct('W3m')}, P1 {pct('P1m')}")
    lines += ["", "per model: " + "; ".join(f"{m} {v}" for m, v in per.items()), f"VERDICT (rule of the entry): {overall(per)}"]
    os.makedirs(out_dir, exist_ok=True)
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(out_dir, "so7_summary.csv"), index=False)
    open(os.path.join(out_dir, "so7_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=OUT_DEFAULT)
    ap.add_argument("--stored_dir", default=os.path.join("results", "final"))
    ap.add_argument("--so5_dir", default=SO5_DEFAULT)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out_dir, a.stored_dir, a.so5_dir)
    else:
        run(a.model_id, a.adapter, a.out_dir)
