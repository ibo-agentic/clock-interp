"""final_round.py -- final round, parts 1 and 2 (PREREG_MECHANISM.md twenty-ninth entry; exploratory; text only).
PART 1 (--parts clock): clock order x conversion, the original 432 keys (3 lead-ins x N 1-12 x H 1-12), cells
  A  minute first, conversion (the existing b2 prompt)            B  hour first, conversion (the twenty-third-entry flipped prompt)
  C  minute first, no conversion, minimal wording ("The minute is M")   D  its hour-first version
  C' (Cp) minute first, no conversion, parallel hand wording ("... pointing at minute M")   D' (Dp) its hour-first version      M = (N mod 12) x 5
PART 2 (--parts tasks): money (x5) and eggs (x12), each a full 2 x 2: RC reorder + conversion, RN reorder without conversion, IC in order + conversion, IN in order without conversion; 288 keys per cell.
Decoding as before: greedy, max_new_tokens 32, adapter.build_inputs(None, prompt) -> adapter.generate_answer (Qwen: CLOCK_REP_PENALTY=1.0, Gemma: CLOCK_DTYPE=bfloat16, set by the notebook). Raw replies only;
labels by analysis/analyze_final_round.py.  A smoke gate per part runs first (5 keys per cell; a part whose replies parse in fewer than half of the cases of any cell is skipped).
usage: python final_round.py --model_id <hf id> --adapter <name> [--parts clock,tasks] [--out_dir results/final] [--smoke]"""
import argparse
import datetime
import json
import os
import re
import sys
import time

import numpy as np

import conversion_test as CT
import order_generality as OG
from text_only_v2 import LEAD_INS, with_lead_in

Q_TAIL = "What time does the clock show? Answer only in HH:MM format."
CLOCK_T = {
    "A": "The long minute hand is pointing at the number {N}, and the short hour hand is pointing at the number {H}. " + Q_TAIL,
    "B": "The short hour hand is pointing at the number {H}, and the long minute hand is pointing at the number {N}. " + Q_TAIL,
    "C": "The minute is {M}, and the short hour hand is pointing at the number {H}. " + Q_TAIL,
    "D": "The short hour hand is pointing at the number {H}, and the minute is {M}. " + Q_TAIL,
    "Cp": "The long minute hand is pointing at minute {M}, and the short hour hand is pointing at the number {H}. " + Q_TAIL,
    "Dp": "The short hour hand is pointing at the number {H}, and the long minute hand is pointing at minute {M}. " + Q_TAIL,
}
CLOCK_CELLS = ["A", "B", "C", "D", "Cp", "Dp"]
TASK_T = {
    "money": {"RC": "There are {v} nickels and {u} dollars. Write the amount as $D.CC.", "RN": "There are {c} cents and {u} dollars. Write the amount as $D.CC.",
              "IC": "There are {u} dollars and {v} nickels. Write the amount as $D.CC.", "IN": "There are {u} dollars and {c} cents. Write the amount as $D.CC."},
    "eggs": {"RC": "There are {v} dozen eggs in box {u}. Write it as box number-egg count.", "RN": "There are {c} eggs in box {u}. Write it as box number-egg count.",
             "IC": "Box {u} holds {v} dozen eggs. Write it as box number-egg count.", "IN": "Box {u} holds {c} eggs. Write it as box number-egg count."},
}
TASK_CELLS = ["RC", "RN", "IC", "IN"]
FACTOR = {"money": 5, "eggs": 12}


def minute_of(n):
    return (n % 12) * 5


def clock_keys():
    return CT.build_groups()                                   # (lead, N, H), 432


def clock_prompt(cell, lead, n, h):
    return with_lead_in(LEAD_INS[lead], CLOCK_T[cell].format(N=n, H=h, M=minute_of(n)))


def task_keys(task):
    """(u, v): u = the slot-1 number (dollars D 1-24 / box B 1-36), v = the slot-2 SOURCE number (nickels N 1-12 / dozens K 1-8)."""
    if task == "money":
        return [(d, n) for d in range(1, 25) for n in range(1, 13)]     # 288
    if task == "eggs":
        return [(b, k) for b in range(1, 37) for k in range(1, 9)]      # 288
    raise ValueError(task)


def task_prompt(task, cell, u, v):
    return TASK_T[task][cell].format(u=u, v=v, c=FACTOR[task] * v)


def truth(task, u, v):
    return (u, FACTOR[task] * v)


def check_prompts():
    """Prompt assertions (twenty-ninth entry, item 9)."""
    for lead, n, h in clock_keys():
        a, b = clock_prompt("A", lead, n, h), clock_prompt("B", lead, n, h)
        assert a == CT.prompt_for(lead, n, h), "A differs from the existing b2 prompt"
        assert b == OG.clock_prompt("flipped", lead, n, h), "B differs from the twenty-third-entry flipped prompt"
        m = minute_of(n)
        # C' / D' differ from A / B ONLY in the minute-hand target ("the number N" -> "minute M")
        assert clock_prompt("Cp", lead, n, h) == a.replace(f"long minute hand is pointing at the number {n},", f"long minute hand is pointing at minute {m},", 1)
        assert clock_prompt("Dp", lead, n, h) == b.replace(f"long minute hand is pointing at the number {n}.", f"long minute hand is pointing at minute {m}.", 1)
        # C / D replace the whole minute clause
        assert clock_prompt("C", lead, n, h) == a.replace(f"The long minute hand is pointing at the number {n},", f"The minute is {m},", 1)
        assert clock_prompt("D", lead, n, h) == b.replace(f"the long minute hand is pointing at the number {n}.", f"the minute is {m}.", 1)
    for task in TASK_T:
        for u, v in task_keys(task):
            p = {c: task_prompt(task, c, u, v) for c in TASK_CELLS}
            assert all(len(re.findall(r"\d+", x)) == 2 for x in p.values())
            if task == "money":
                assert p["RN"] == p["RC"].replace(f"{v} nickels", f"{5 * v} cents") and p["IN"] == p["IC"].replace(f"{v} nickels", f"{5 * v} cents")
                assert p["IC"] == f"There are {u} dollars and {v} nickels. Write the amount as $D.CC."
            else:
                assert p["RN"] == p["RC"].replace(f"{v} dozen eggs", f"{12 * v} eggs") and p["IN"] == p["IC"].replace(f"{v} dozen eggs", f"{12 * v} eggs")
    return True


def parse_clock(text):
    import mech_lib as ML
    return ML.parse_hhmm(str(text))


def parse_task(task, text):
    from textnorm import normalize_reply
    t = normalize_reply(str(text))
    m = re.search(r"\$?\s*(\d{1,3})\.(\d{2})", t) if task == "money" else re.search(r"(\d{1,2})\s*[-–]\s*(\d{1,3})", t)
    return (int(m.group(1)), int(m.group(2))) if m else None


def label_task(task, u, v, cell, parsed):
    """correct / leak / swap / omission / rb_other / other / unparsed (see the twenty-ninth entry, item 5). ambiguous keys (u == v or u == factor*v) are flagged by the analysis."""
    if parsed is None:
        return "unparsed"
    a, b = parsed
    f = FACTOR[task]
    if (a, b) == truth(task, u, v):
        return "correct"
    slot1_into_2 = b in (f * u, u)
    src = (v, f * v)
    if a == u and slot1_into_2:
        return "leak"
    if a in src and slot1_into_2:
        return "swap"
    if slot1_into_2:
        return "rb_other"
    if a == u and b == v and cell in ("RC", "IC"):
        return "omission"
    return "other"


def block_task(task):
    """For battery_blocks.py: (half keys of the RC cell, prompt(u, v) of the RC cell, order). RC gives the slot-2 source number first, so order = slot2_first."""
    hk = task_keys(task)[::2]                                   # every other key in sorted (u, v) order: 144
    return hk, (lambda u, v: task_prompt(task, "RC", u, v)), "slot2_first"


def run(model_id, adapter_name, parts, out_dir, max_new, smoke):
    import pandas as pd
    from tqdm import tqdm
    from transformers import set_seed
    from adapters import get_adapter
    set_seed(0)
    assert check_prompts()
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    generate_all(adapter, model_id, parts, out_dir, max_new, smoke)


def _gen(adapter, prompt, max_new):
    return adapter.generate_answer(adapter.build_inputs(None, prompt), max_new_tokens=max_new)


def generate_all(adapter, model_id, parts, out_dir, max_new, smoke):
    import pandas as pd
    from tqdm import tqdm
    from adapters import output_dir_for
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    t0 = time.time()
    suffix = "_smoke" if smoke else ""
    cfg = {"script": "final_round.py", "model": adapter.short_name, "model_id": model_id, "parts": parts, "max_new_tokens": max_new, "smoke": smoke,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "prompts": {"clock": CLOCK_T, "tasks": TASK_T}, "prompt_check": "passed", "smoke_gate": {}, "parts_skipped": []}

    def gate(name, items, parse):
        n_ok = {}
        for cell, prompt in items:
            raw = _gen(adapter, prompt, max_new)
            n_ok.setdefault(cell, [0, 0])
            n_ok[cell][0] += int(parse(raw) is not None)
            n_ok[cell][1] += 1
        ok = all(a >= 0.5 * b for a, b in n_ok.values())
        cfg["smoke_gate"][name] = {"pass": ok, "parse": {c: f"{a}/{b}" for c, (a, b) in n_ok.items()}}
        print(f"SMOKE GATE {name}: {cfg['smoke_gate'][name]['parse']} -> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            cfg["parts_skipped"].append(name)
        return ok

    if "clock" in parts:
        ks = clock_keys()
        sk = [ks[i] for i in np.unique(np.round(np.linspace(0, len(ks) - 1, 5)).astype(int))]
        if gate("clock", [(c, clock_prompt(c, *k)) for c in CLOCK_CELLS for k in sk], parse_clock_ok):
            rows = []
            for lead, n, h in tqdm(ks[:: max(1, len(ks) // 5)][:5] if smoke else ks, desc=f"clock [{adapter.short_name}]"):
                for cell in CLOCK_CELLS:
                    p = clock_prompt(cell, lead, n, h)
                    rows.append({"model": adapter.short_name, "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "minute_given": minute_of(n), "prompt": p, "raw_output": _gen(adapter, p, max_new)})
            pd.DataFrame(rows).to_csv(os.path.join(out_base, f"final_clock{suffix}.csv"), index=False)
            print(f"wrote final_clock{suffix}.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    if "tasks" in parts:
        for task in TASK_T:
            ks = task_keys(task)
            sk = [ks[i] for i in np.unique(np.round(np.linspace(0, len(ks) - 1, 5)).astype(int))]
            if not gate(task, [(c, task_prompt(task, c, u, v)) for c in TASK_CELLS for (u, v) in sk], lambda r, t=task: parse_task(t, r)):
                continue
            rows = []
            for u, v in tqdm(ks[:: max(1, len(ks) // 5)][:5] if smoke else ks, desc=f"{task} [{adapter.short_name}]"):
                for cell in TASK_CELLS:
                    p = task_prompt(task, cell, u, v)
                    rows.append({"model": adapter.short_name, "task": task, "cell": cell, "u": u, "v": v, "prompt": p, "raw_output": _gen(adapter, p, max_new)})
            pd.DataFrame(rows).to_csv(os.path.join(out_base, f"final_{task}{suffix}.csv"), index=False)
            print(f"wrote final_{task}{suffix}.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, f"final_run_config{suffix}.json"), "w"), indent=1)
    if len(cfg["parts_skipped"]) == len([p for p in ("clock",) if p in parts]) + (2 if "tasks" in parts else 0):
        sys.exit("SMOKE GATE FAILED for every part")


def parse_clock_ok(raw):
    h, m = parse_clock(raw)
    return None if m is None else (h, m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--parts", default="clock,tasks")
    ap.add_argument("--out_dir", default=os.path.join("results", "final"))
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model_id, a.adapter, [p.strip() for p in a.parts.split(",")], a.out_dir, a.max_new_tokens, a.smoke)
