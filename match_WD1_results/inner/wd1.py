"""wd1.py -- WD1, the shared-wording test (PREREG_MECHANISM.md fortieth entry; exploratory; text only).
Removes only feature (b), the shared role-free phrase "the number X", from cell A: the hour clause becomes "the short hour hand is pointing at hour H".
  A'' (App) minute first: "The long minute hand is pointing at the number N, and the short hour hand is pointing at hour H. ..."
  B'' (Bpp) hour first:   "The short hour hand is pointing at hour H, and the long minute hand is pointing at the number N. ..."
Same lead-ins (0-2), keys (432) and question as cell A. Decoding as FIN-1 / FIN-2 (greedy, max_new_tokens 32, adapter.build_inputs(None, prompt) -> adapter.generate_answer;
Qwen: CLOCK_REP_PENALTY=1.0, Gemma / InternVL: CLOCK_DTYPE=bfloat16, set by the notebook). Raw replies only; labels by analysis/analyze_WD1.py.
A smoke gate runs first (5 evenly spaced keys per cell; the model is skipped if fewer than half of the replies of any cell parse); the smoke replies are SAVED (wd1_smoke.csv).
usage: python wd1.py --model_id <hf id> --adapter <name> [--out_dir results/wd1] [--smoke]"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

import final_round as FR

WD_CELLS = ["App", "Bpp"]
BASE = {"App": "A", "Bpp": "B"}


def keys():
    return FR.clock_keys()                                     # (lead, N, H), 432


def _replace_hour(p, h):
    old, new = f"short hour hand is pointing at the number {h}", f"short hour hand is pointing at hour {h}"
    assert p.count(old) == 1, (p, old)
    return p.replace(old, new, 1)


def wd_prompt(cell, lead, n, h):
    return _replace_hour(FR.clock_prompt(BASE[cell], lead, n, h), h)


def check_prompts():
    """Fortieth entry, item 2."""
    for lead, n, h in keys():
        a, b = FR.clock_prompt("A", lead, n, h), FR.clock_prompt("B", lead, n, h)
        app, bpp = wd_prompt("App", lead, n, h), wd_prompt("Bpp", lead, n, h)
        assert app == a.replace(f"short hour hand is pointing at the number {h}", f"short hour hand is pointing at hour {h}", 1)
        assert bpp == b.replace(f"short hour hand is pointing at the number {h}", f"short hour hand is pointing at hour {h}", 1)
        mc = f"The long minute hand is pointing at the number {n}"
        assert mc in a and mc in app, "minute clause differs from cell A"
        assert app.count("the number") == 1 and bpp.count("the number") == 1
        assert app.endswith(FR.Q_TAIL) and bpp.endswith(FR.Q_TAIL)
    return True


def generate_all(adapter, model_id, out_dir, max_new, smoke):
    import pandas as pd
    from tqdm import tqdm
    from adapters import output_dir_for
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    t0 = time.time()
    suffix = "_smoke" if smoke else ""
    cfg = {"script": "wd1.py", "model": adapter.short_name, "model_id": model_id, "max_new_tokens": max_new, "smoke": smoke,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "prompt_example": {c: wd_prompt(c, 0, 7, 3) for c in WD_CELLS}, "prompt_check": "passed", "smoke_gate": {}}
    ks = keys()
    sk = [ks[i] for i in np.unique(np.round(np.linspace(0, len(ks) - 1, 5)).astype(int))]
    srows, n_ok = [], {}
    for c in WD_CELLS:
        for lead, n, h in sk:
            p = wd_prompt(c, lead, n, h)
            raw = FR._gen(adapter, p, max_new)
            parsed = FR.parse_clock_ok(raw) is not None
            srows.append({"model": adapter.short_name, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "prompt": p, "raw_output": raw, "parsed": parsed})
            n_ok.setdefault(c, [0, 0])
            n_ok[c][0] += int(parsed)
            n_ok[c][1] += 1
    pd.DataFrame(srows).to_csv(os.path.join(out_base, f"wd1_smoke{suffix}.csv"), index=False)
    ok = all(a >= 0.5 * b for a, b in n_ok.values())
    cfg["smoke_gate"] = {"pass": ok, "parse": {c: f"{a}/{b}" for c, (a, b) in n_ok.items()}}
    print(f"SMOKE GATE wd1: {cfg['smoke_gate']['parse']} -> {'PASS' if ok else 'FAIL'}  (replies saved to wd1_smoke{suffix}.csv)", flush=True)
    if ok:
        rows = []
        for lead, n, h in tqdm(ks[:: max(1, len(ks) // 5)][:5] if smoke else ks, desc=f"wd1 [{adapter.short_name}]"):
            for c in WD_CELLS:
                p = wd_prompt(c, lead, n, h)
                rows.append({"model": adapter.short_name, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "minute_given": FR.minute_of(n), "prompt": p,
                             "raw_output": FR._gen(adapter, p, max_new)})
        pd.DataFrame(rows).to_csv(os.path.join(out_base, f"wd1{suffix}.csv"), index=False)
        print(f"wrote wd1{suffix}.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, f"wd1_run_config{suffix}.json"), "w"), indent=1)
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
    ap.add_argument("--out_dir", default=os.path.join("results", "wd1"))
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model_id, a.adapter, a.out_dir, a.max_new_tokens, a.smoke)
