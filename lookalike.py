"""lookalike.py -- the look-alike test (PREREG_MECHANISM.md thirty-second entry; exploratory; text only).
Conversion vs look-alike numbers: the minute is given directly (no conversion) but as a number 1-12, the same range as the hour.
  E  minute first: "The long minute hand is pointing at minute M, and the short hour hand is pointing at the number H. ..."   (= the C' prompt with M = N instead of (N mod 12) x 5)
  F  hour first:   "The short hour hand is pointing at the number H, and the long minute hand is pointing at minute M. ..."  (= the D' prompt with the same change)
Keys: the original 432 clock keys (3 lead-ins x N 1-12 x H 1-12), M = N. Decoding as in final_round.py (greedy, max_new_tokens 32, adapter.build_inputs(None, prompt) -> adapter.generate_answer;
Qwen: CLOCK_REP_PENALTY=1.0, Gemma: CLOCK_DTYPE=bfloat16, set by the notebook). Raw replies only; labels by analysis/analyze_lookalike.py.
A smoke gate runs first (5 evenly spaced keys per cell; the model is skipped if fewer than half of the replies of any cell parse); the smoke replies are SAVED (lookalike_smoke.csv).
usage: python lookalike.py --model_id <hf id> --adapter <name> [--out_dir results/lookalike] [--smoke]"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

import final_round as FR
from text_only_v2 import LEAD_INS, with_lead_in

LA_T = {"E": FR.CLOCK_T["Cp"], "F": FR.CLOCK_T["Dp"]}
LA_CELLS = ["E", "F"]


def keys():
    return FR.clock_keys()                                     # (lead, N, H), 432


def la_prompt(cell, lead, n, h):
    return with_lead_in(LEAD_INS[lead], LA_T[cell].format(N=n, H=h, M=n))


def check_prompts():
    """E / F differ from the C' / D' prompt of the same key ONLY in the minute value ((N mod 12) x 5 -> N)."""
    for lead, n, h in keys():
        m5 = FR.minute_of(n)
        cp, dp = FR.clock_prompt("Cp", lead, n, h), FR.clock_prompt("Dp", lead, n, h)
        assert la_prompt("E", lead, n, h) == cp.replace(f"pointing at minute {m5},", f"pointing at minute {n},", 1)
        assert la_prompt("F", lead, n, h) == dp.replace(f"pointing at minute {m5}.", f"pointing at minute {n}.", 1)
        assert f"pointing at minute {n}" in la_prompt("E", lead, n, h) and f"pointing at minute {n}" in la_prompt("F", lead, n, h)
    return True


def generate_all(adapter, model_id, out_dir, max_new, smoke):
    import pandas as pd
    from tqdm import tqdm
    from adapters import output_dir_for
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    t0 = time.time()
    suffix = "_smoke" if smoke else ""
    cfg = {"script": "lookalike.py", "model": adapter.short_name, "model_id": model_id, "max_new_tokens": max_new, "smoke": smoke,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "prompts": LA_T, "prompt_check": "passed", "smoke_gate": {}}
    ks = keys()
    sk = [ks[i] for i in np.unique(np.round(np.linspace(0, len(ks) - 1, 5)).astype(int))]
    srows, n_ok = [], {}
    for c in LA_CELLS:
        for lead, n, h in sk:
            p = la_prompt(c, lead, n, h)
            raw = FR._gen(adapter, p, max_new)
            parsed = FR.parse_clock_ok(raw) is not None
            srows.append({"model": adapter.short_name, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "minute_given": n, "prompt": p, "raw_output": raw, "parsed": parsed})
            n_ok.setdefault(c, [0, 0])
            n_ok[c][0] += int(parsed)
            n_ok[c][1] += 1
    pd.DataFrame(srows).to_csv(os.path.join(out_base, f"lookalike_smoke{suffix}.csv"), index=False)
    ok = all(a >= 0.5 * b for a, b in n_ok.values())
    cfg["smoke_gate"] = {"pass": ok, "parse": {c: f"{a}/{b}" for c, (a, b) in n_ok.items()}}
    print(f"SMOKE GATE lookalike: {cfg['smoke_gate']['parse']} -> {'PASS' if ok else 'FAIL'}  (replies saved to lookalike_smoke{suffix}.csv)", flush=True)
    if ok:
        rows = []
        for lead, n, h in tqdm(ks[:: max(1, len(ks) // 5)][:5] if smoke else ks, desc=f"lookalike [{adapter.short_name}]"):
            for c in LA_CELLS:
                p = la_prompt(c, lead, n, h)
                rows.append({"model": adapter.short_name, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "minute_given": n, "prompt": p, "raw_output": FR._gen(adapter, p, max_new)})
        pd.DataFrame(rows).to_csv(os.path.join(out_base, f"lookalike{suffix}.csv"), index=False)
        print(f"wrote lookalike{suffix}.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, f"lookalike_run_config{suffix}.json"), "w"), indent=1)
    if not ok:
        sys.exit("SMOKE GATE FAILED")


def run(model_id, adapter_name, out_dir, max_new, smoke):
    from transformers import set_seed
    from adapters import get_adapter
    set_seed(0)
    assert check_prompts()
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    generate_all(adapter, model_id, out_dir, max_new, smoke)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=os.path.join("results", "lookalike"))
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model_id, a.adapter, a.out_dir, a.max_new_tokens, a.smoke)
