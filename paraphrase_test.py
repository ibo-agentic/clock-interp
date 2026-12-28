"""paraphrase_test.py -- SO5: is the role error robust to the wording of the two hand clauses? (PREREG_MECHANISM.md fifty-seventh entry; PRE-RUN; EXPLORATORY; text only).

Three small VLMs, dtypes as cell A in the final round (Qwen fp16 rp 1.0, InternVL3-2B bf16, Gemma bf16), greedy, 32 new tokens, batch size 1, NO lead-in: 144 keys (N, H) per cell, 130 scored.
Cells: A and B (the stored wording, re-run as reference) and four paraphrases P1-P4, each minute first ("m") and hour first ("h"), followed by the unchanged final question.
Role error = lw1.score "rb" (same excluded keys).
Rule: paraphrase Pk holds for a model if parse >= 80% in Pkm and Pkh, RB(Pkm) >= 0.5 x RB(A), RB(Pkm) >= 10, and hour first removes >= 50%: (RB(Pkm) - RB(Pkh)) / RB(Pkm) >= 0.5.
A model supports "robust to wording" if >= 3 of 4 paraphrases hold. Not interpretable: cell A parse < 80%, or fewer than 3 interpretable paraphrases.
Overall: ROBUST TO WORDING if >= 2 of 3 models support it; NOT INTERPRETABLE if fewer than 2 models are interpretable; otherwise NOT SHOWN.
usage:
  python paraphrase_test.py --model_id <hf id> --adapter <name> [--out_dir results/so5_paraphrase]
  python paraphrase_test.py --analyze [--out_dir results/so5_paraphrase] [--stored_dir results/final]"""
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
PARSE_VALID, MIN_RB, HALF_OF_A, HOUR_REMOVES, PARA_MIN, MODEL_MIN = 0.80, 10, 0.5, 0.5, 3, 2
OUT_DEFAULT = os.path.join("results", "so5_paraphrase")
CODE_FILES = ["paraphrase_test.py", "slot_order.py", "final_round.py", "lw1.py", "conversion_test.py", "order_generality.py", "text_only_v2.py", "textnorm.py", "adapters.py"]
WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
PARA = {
    "P1m": "The minute hand points to {N} and the hour hand points to {H}.",
    "P1h": "The hour hand points to {H} and the minute hand points to {N}.",
    "P2m": "On an analog clock, the minute hand is at {N} while the hour hand is at {H}.",
    "P2h": "On an analog clock, the hour hand is at {H} while the minute hand is at {N}.",
    "P3m": "The clock's long hand, for minutes, is on the {N}, and its short hand, for hours, is on the {H}.",
    "P3h": "The clock's short hand, for hours, is on the {H}, and its long hand, for minutes, is on the {N}.",
    "P4m": "The long minute hand is pointing at the number {Nw}, and the short hour hand is pointing at the number {Hw}.",
    "P4h": "The short hour hand is pointing at the number {Hw}, and the long minute hand is pointing at the number {Nw}.",
}
PARAS = ["P1", "P2", "P3", "P4"]
CELLS = ["A", "B"] + list(PARA)


def keys():
    return [k for k in FR.clock_keys() if k[0] == 0]


def prompt_of(cell, n, h):
    if cell in ("A", "B"):
        return FR.clock_prompt(cell, 0, n, h)
    return PARA[cell].format(N=n, H=h, Nw=WORDS[n - 1], Hw=WORDS[h - 1]) + " " + FR.Q_TAIL


def check_prompts():
    assert LEAD_INS[0] == "" and len(keys()) == 144 and len({(n, h) for _, n, h in keys()}) == 144
    for _, n, h in keys():
        a = prompt_of("A", n, h)
        assert a.startswith("The long minute hand is pointing at the number") and a.endswith(FR.Q_TAIL)
        # P4 is cells A / B with the numbers written as words
        for c, ref in (("P4m", a), ("P4h", prompt_of("B", n, h))):
            assert prompt_of(c, n, h) == ref.replace(f"number {n},", f"number {WORDS[n - 1]},").replace(f"number {h},", f"number {WORDS[h - 1]},").replace(f"number {n}.", f"number {WORDS[n - 1]}.").replace(f"number {h}.", f"number {WORDS[h - 1]}.")
        for c in PARA:
            assert prompt_of(c, n, h).endswith(". " + FR.Q_TAIL)
    return True


# ---------------------------------------------------------------- rule
def paraphrase_result(a_rb, m, h):
    """m, h: (parsed of 144, role errors) of the minute-first / hour-first cell. -> 'holds' / 'fails' / 'not_interpretable'."""
    if m[0] / 144 < PARSE_VALID or h[0] / 144 < PARSE_VALID:
        return "not_interpretable"
    ok = m[1] >= HALF_OF_A * a_rb and m[1] >= MIN_RB and (m[1] - h[1]) >= HOUR_REMOVES * m[1]
    return "holds" if ok else "fails"


def model_result(a_parsed, results):
    """results: {P: paraphrase_result}. -> 'robust' / 'not_robust' / 'not_interpretable'."""
    if a_parsed / 144 < PARSE_VALID or sum(r != "not_interpretable" for r in results.values()) < PARA_MIN:
        return "not_interpretable"
    return "robust" if sum(r == "holds" for r in results.values()) >= PARA_MIN else "not_robust"


def overall(per_model):
    if sum(v != "not_interpretable" for v in per_model.values()) < MODEL_MIN:
        return "NOT INTERPRETABLE (fewer than 2 models can be interpreted)"
    return "ROBUST TO WORDING" if sum(v == "robust" for v in per_model.values()) >= MODEL_MIN else "NOT SHOWN TO BE ROBUST TO WORDING"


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
    cfg = {"script": "paraphrase_test.py", "model": adapter.short_name, "model_id": model_id, "cells": CELLS, "n_keys": 144, "max_new_tokens": MAX_NEW,
           "model_dtype": str(getattr(getattr(adapter, "model", None), "dtype", None)), "env": {e: os.environ.get(e) for e in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "templates": PARA, "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "code_sha256_16": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16] for f in CODE_FILES if os.path.exists(os.path.join(ROOT, f))}}
    rows = []
    for cell in CELLS:
        for _, n, h in tqdm(keys(), desc=f"{cell} [{adapter.short_name}]", mininterval=60):
            p = prompt_of(cell, n, h)
            raw = adapter.generate_answer(adapter.build_inputs(None, p), max_new_tokens=MAX_NEW)
            rows.append({"model": adapter.short_name, "cell": cell, "lead_in_id": 0, "position": n, "hour": h, "prompt": p, "raw_output": raw})
        pd.DataFrame(rows).to_csv(os.path.join(out, "paraphrase.csv"), index=False)
        print(f"wrote paraphrase.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out, "paraphrase_run_config.json"), "w"), indent=1)


# ---------------------------------------------------------------- analysis (CPU)
def cell_counts(d):
    s = [LW.score(r.raw_output, int(r.position), int(r.hour)) for r in d.itertuples()]
    return {"parsed": sum(x["parsed"] for x in s), "scored": sum(x["scored"] for x in s), "role_errors": sum(x["rb"] for x in s), "full_swaps": sum(x["swap"] for x in s),
            "minute_correct": sum(x["minute_ok"] for x in s)}


def stored_identical(d, cell, model, stored_dir):
    import pandas as pd
    p = os.path.join(stored_dir, model, "final_clock.csv")
    if not os.path.exists(p):
        return None
    s = pd.read_csv(p, keep_default_na=False)
    s = s[(s.cell == cell) & (s.lead_in_id == 0)]
    ref = {(int(r.position), int(r.hour)): str(r.raw_output) for r in s.itertuples()}
    return sum(ref.get((int(r.position), int(r.hour))) == str(r.raw_output) for r in d.itertuples())


def analyze(out_dir, stored_dir=os.path.join("results", "final")):
    import pandas as pd
    lines = ["=== SO5: paraphrases (exploratory; no lead-in; 144 keys per cell, role errors of 130 scored) ==="]
    srows, per = [], {}
    for m in MODELS:
        p = os.path.join(out_dir, m, "paraphrase.csv")
        lines.append(f"\n{m}:")
        d = pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else None
        if d is None or any(len(d[d.cell == c]) != 144 for c in CELLS):
            per[m] = "not_interpretable"
            lines.append("  not run or incomplete -> NOT INTERPRETABLE")
            continue
        c = {cell: cell_counts(d[d.cell == cell]) for cell in CELLS}
        for cell in CELLS:
            ident = stored_identical(d[d.cell == cell], cell, m, stored_dir) if cell in ("A", "B") else None
            srows.append({"model": m, "cell": cell, **c[cell], "identical_to_stored": ident})
            lines.append(f"  {cell:<4} parsed {c[cell]['parsed']}/144  role errors {c[cell]['role_errors']}/{c[cell]['scored']}  full swaps {c[cell]['full_swaps']}  minute correct {c[cell]['minute_correct']}"
                         + (f"  | identical to stored (no lead-in) {ident if ident is not None else 'stored file not found'}/144" if cell in ("A", "B") else ""))
        a_rb = c["A"]["role_errors"]
        res = {k: paraphrase_result(a_rb, (c[k + "m"]["parsed"], c[k + "m"]["role_errors"]), (c[k + "h"]["parsed"], c[k + "h"]["role_errors"])) for k in PARAS}
        per[m] = model_result(c["A"]["parsed"], res)
        lines.append("  " + ", ".join(f"{k} {v}" for k, v in res.items()) + f"  -> model {per[m]}")
    lines += ["", "per model: " + "; ".join(f"{m} {v}" for m, v in per.items()), f"VERDICT (rule of the entry): {overall(per)}"]
    os.makedirs(out_dir, exist_ok=True)
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(out_dir, "so5_summary.csv"), index=False)
    open(os.path.join(out_dir, "so5_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=OUT_DEFAULT)
    ap.add_argument("--stored_dir", default=os.path.join("results", "final"))
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out_dir, a.stored_dir)
    else:
        run(a.model_id, a.adapter, a.out_dir)
