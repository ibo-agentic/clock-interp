"""order_generality.py -- "order and generality" (PREREG_MECHANISM.md twenty-third entry; exploratory, text only, no image).

PART 1 (--parts clock): the two-hand text-only clock prompt in the ORIGINAL order (minute hand first, the existing b2 phrasing + first 3 lead-ins, conversion_test.prompt_for) and in the
  FLIPPED order (hour hand first). Same 432 keys (lead x N x H). Both orders are run in the same session.
PART 2 (--parts date): "The month is M and the day is D. Write the date as MM/DD." (month first) and "The day is D and the month is M. Write the date as MM/DD." (day first),
  M in 1..12, D in 1..28, all 336 keys per order.
Decoding as the original text-only runs: greedy, max_new_tokens 32, adapter.build_inputs(None, prompt) -> adapter.generate_answer. Environment (set by the notebook, not here): CLOCK_DTYPE=bfloat16 for Gemma,
CLOCK_REP_PENALTY=1.0 for the Qwen models. Writes <out_dir>/<model_short>/order_flip.csv, date_task.csv, order_generality_run_config.json (raw replies only; the labels are computed by
analysis/analyze_order_generality.py).

usage: python order_generality.py --model_id <hf id> --adapter <name> [--parts clock,date] [--out_dir results/order_generality] [--max_new_tokens 32] [--smoke]"""
import argparse
import datetime
import json
import os
import re
import sys
import time

import conversion_test as CT
from text_only_v2 import LEAD_INS, with_lead_in

Q_TAIL = "What time does the clock show? Answer only in HH:MM format."
ORIG_T = "The long minute hand is pointing at the number {N}, and the short hour hand is pointing at the number {H}. " + Q_TAIL
FLIP_T = "The short hour hand is pointing at the number {H}, and the long minute hand is pointing at the number {N}. " + Q_TAIL
DATE_MONTH_FIRST = "The month is {M} and the day is {D}. Write the date as MM/DD."
DATE_DAY_FIRST = "The day is {D} and the month is {M}. Write the date as MM/DD."


def clock_keys():
    return CT.build_groups()                         # (lead, N, H): 3 x 12 x 12 = 432


def clock_prompt(order, lead, n, h):
    t = ORIG_T if order == "original" else FLIP_T
    return with_lead_in(LEAD_INS[lead], t.format(N=n, H=h))


def date_keys():
    return [(m, d) for m in range(1, 13) for d in range(1, 29)]       # 336


def date_prompt(order, m, d):
    return (DATE_MONTH_FIRST if order == "month_first" else DATE_DAY_FIRST).format(M=m, D=d)


def check_prompts():
    """V2 (twenty-third entry): the original prompt equals conversion_test.prompt_for (so the re-run is the earlier prompt) and the flipped prompt is the original with the two clauses exchanged."""
    pat = re.compile(r"^(?P<lead>.*?)(?P<a>The long minute hand is pointing at the number (?P<n>\d+)), and (?P<b>the short hour hand is pointing at the number (?P<h>\d+))\. " + re.escape(Q_TAIL) + "$", re.S)
    for lead, n, h in clock_keys():
        o, f = clock_prompt("original", lead, n, h), clock_prompt("flipped", lead, n, h)
        assert o == CT.prompt_for(lead, n, h), "original prompt differs from conversion_test.prompt_for"
        m = pat.match(o)
        assert m and int(m["n"]) == n and int(m["h"]) == h
        swapped = f"{m['lead']}{m['b'][0].upper() + m['b'][1:]}, and {m['a'][0].lower() + m['a'][1:]}. {Q_TAIL}"
        assert f == swapped, f"flipped prompt is not the original with the clauses exchanged: {f!r} vs {swapped!r}"
    return True


def run(model_id, adapter_name, parts, out_dir, max_new_tokens, smoke):
    from transformers import set_seed
    from adapters import get_adapter
    set_seed(0)
    assert check_prompts()
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    generate_all(adapter, model_id, parts, out_dir, max_new_tokens, smoke)


def generate_all(adapter, model_id, parts, out_dir, max_new_tokens, smoke):
    import pandas as pd
    from tqdm import tqdm
    from adapters import output_dir_for
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    suffix = "_smoke" if smoke else ""
    t0 = time.time()
    cfg = {"script": "order_generality.py", "model": adapter.short_name, "model_id": model_id or adapter.default_model_id, "parts": parts, "max_new_tokens": max_new_tokens,
           "smoke": smoke, "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")}, "decoding": "greedy; adapter.build_inputs(None, prompt) -> adapter.generate_answer",
           "prompts": {"original": ORIG_T, "flipped": FLIP_T, "date_month_first": DATE_MONTH_FIRST, "date_day_first": DATE_DAY_FIRST}, "lead_ins_used": LEAD_INS[:CT.N_LEAD_INS],
           "V2_prompt_check": "passed (original == conversion_test.prompt_for; flipped == clauses exchanged; all 432 keys)"}
    if "clock" in parts:
        keys = clock_keys()
        if smoke:
            keys = keys[:: max(1, len(keys) // 5)][:5]
        rows = []
        for lead, n, h in tqdm(keys, desc=f"order flip [{adapter.short_name}]"):
            for order in ("original", "flipped"):
                prompt = clock_prompt(order, lead, n, h)
                raw = adapter.generate_answer(adapter.build_inputs(None, prompt), max_new_tokens=max_new_tokens)
                rows.append({"model": adapter.short_name, "order": order, "lead_in_id": lead, "position": n, "hour": h, "prompt": prompt, "raw_output": raw})
        pd.DataFrame(rows).to_csv(os.path.join(out_base, f"order_flip{suffix}.csv"), index=False)
        cfg["n_clock_generations"] = len(rows)
        print(f"wrote order_flip{suffix}.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
        if smoke:
            for r in rows[:6]:
                print(f"   [{r['order']}] N={r['position']} H={r['hour']}: {r['raw_output']!r}")
            import mech_lib as ML
            okc = sum(ML.parse_hhmm(r["raw_output"])[1] is not None for r in rows)
            print(f"SMOKE clock: {okc}/{len(rows)} replies parse as HH:MM", flush=True)
            if okc < 0.5 * len(rows):
                sys.exit("SMOKE GATE FAILED: fewer than half of the clock replies parse")
    if "date" in parts:
        keys = date_keys()
        if smoke:
            keys = keys[:: max(1, len(keys) // 5)][:5]
        rows = []
        for m, d in tqdm(keys, desc=f"date task [{adapter.short_name}]"):
            for order in ("month_first", "day_first"):
                prompt = date_prompt(order, m, d)
                raw = adapter.generate_answer(adapter.build_inputs(None, prompt), max_new_tokens=max_new_tokens)
                rows.append({"model": adapter.short_name, "order": order, "month": m, "day": d, "prompt": prompt, "raw_output": raw})
        pd.DataFrame(rows).to_csv(os.path.join(out_base, f"date_task{suffix}.csv"), index=False)
        cfg["n_date_generations"] = len(rows)
        print(f"wrote date_task{suffix}.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
        if smoke:
            for r in rows[:6]:
                print(f"   [{r['order']}] M={r['month']} D={r['day']}: {r['raw_output']!r}")
            from textnorm import normalize_reply
            okd = sum(re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", normalize_reply(str(r["raw_output"]))) is not None for r in rows)
            print(f"SMOKE date: {okd}/{len(rows)} replies parse as MM/DD", flush=True)
            if okd < 0.5 * len(rows):
                sys.exit("SMOKE GATE FAILED: fewer than half of the date replies parse")
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, f"order_generality_run_config{suffix}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--parts", default="clock,date")
    ap.add_argument("--out_dir", default=os.path.join("results", "order_generality"))
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model_id, a.adapter, [p.strip() for p in a.parts.split(",")], a.out_dir, a.max_new_tokens, a.smoke)
