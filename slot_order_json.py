"""slot_order_json.py -- slot-order follow-up with JSON answers (PREREG_MECHANISM.md, fifty-third entry; PRE-RUN; EXPLORATORY; text only, no image).

The fifty-second entry (slot_order.py) was NOT INTERPRETABLE (S2 "M minutes past H" parsed 75.5% / 67.1%; Gemma skipped). This test keeps the cell A sentence and changes only the final question:
  A   (re-run, the denominator, 32 new tokens, exactly as the stored cell A)  "What time does the clock show? Answer only in HH:MM format."
  S2b (minute first, 64 new tokens)   What time does the clock show? Answer only as JSON in the form {"minute": <number>, "hour": <number>}.
  S3  (hour first,   64 new tokens)   What time does the clock show? Answer only as JSON in the form {"hour": <number>, "minute": <number>}.
Same 432 keys, same 3 lead-ins, greedy, batch size 1, same role-error definition on the 390 scored keys (lw1.score through slot_order.score_minute).

Parser (fixed in the entry): the reply must contain exactly ONE JSON object, found anywhere (text before / after and one code fence are allowed); keys exactly "minute" and "hour" in either order,
no extra or duplicate keys; values non-negative integers or strings of digits only. 35.0, true, null, negative numbers: rejected. Zero objects (a truncated object is not an object) or more than one: unparsed.
Unparsed = not a role error. Forms reported: key order (and whether it matches the requested order), fenced, extra text, string number, unparsed.

Rule (per model; r_S2b = RB(S2b) / RB(A rerun), r_S3 = RB(S3) / RB(A rerun)):
  supports slot-order    : r_S2b <= 30% and r_S3 >= 50%        -> "SLOT-ORDER ACCOUNT" if >= 2 models
  supports role-binding  : r_S2b >= 50% and r_S3 >= 50%        -> "ROLE-BINDING ACCOUNT" if >= 2 models
  otherwise "MIXED"; fewer than 2 interpretable models: "NOT INTERPRETABLE". Valid model: parse >= 80% of 432 in A, S2b and S3, and RB(A rerun) >= 20; smoke gate >= 5 of 10 per cell.

usage:
  python slot_order_json.py --model_id <hf id> --adapter <name> [--out_dir results/slot_order_json] [--smoke]
  python slot_order_json.py --analyze [--out_dir results/slot_order_json] [--stored_dir results/final]"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

import final_round as FR
import lw1 as LW
import slot_order as SO
from text_only_v2 import LEAD_INS, with_lead_in

ROOT = os.path.dirname(os.path.abspath(__file__))
TAIL_S2B = 'What time does the clock show? Answer only as JSON in the form {"minute": <number>, "hour": <number>}.'
TAIL_S3 = 'What time does the clock show? Answer only as JSON in the form {"hour": <number>, "minute": <number>}.'
TAILS = {"S2b": TAIL_S2B, "S3": TAIL_S3}
REQUESTED_ORDER = {"S2b": "minute_first", "S3": "hour_first"}
CELLS = ["S2b", "S3"]
ALL_CELLS = ["A"] + CELLS
MAX_NEW = {"A": 32, "S2b": 64, "S3": 64}
A_SENTENCE = SO.A_SENTENCE
REF_A = SO.REF_A
MODELS = SO.MODELS
N_SMOKE, SMOKE_MIN = 10, 5
PARSE_VALID = 0.80
MIN_RB_A = 20
SO_MAX, RB_MIN = 0.30, 0.50
CODE_FILES = ["slot_order_json.py", "slot_order.py", "final_round.py", "lw1.py", "conversion_test.py", "order_generality.py", "text_only_v2.py", "textnorm.py", "adapters.py"]
DIGITS_RE = re.compile(r"[0-9]+")
FENCE_RE = re.compile(r"```[A-Za-z]*")


# ---------------------------------------------------------------- prompts
def json_prompt(cell, lead, n, h):
    return with_lead_in(LEAD_INS[lead], A_SENTENCE.format(N=n, H=h) + TAILS[cell])


def check_prompts():
    """S2b / S3 differ from the stored cell A prompt only in the final question; S2b and S3 differ from each other only in the key order. All 432 keys."""
    keys = FR.clock_keys()
    assert len(keys) == 432
    for lead, n, h in keys:
        a = FR.clock_prompt("A", lead, n, h)
        p2, p3 = json_prompt("S2b", lead, n, h), json_prompt("S3", lead, n, h)
        for cell, p in (("S2b", p2), ("S3", p3)):
            assert p == a.replace(FR.Q_TAIL, TAILS[cell], 1) and p != a, (cell, lead, n, h)
        assert p2 != p3 and p2.replace('{"minute": <number>, "hour": <number>}', "@@") == p3.replace('{"hour": <number>, "minute": <number>}', "@@")
    return True


# ---------------------------------------------------------------- parser (offline-testable)
def _pairs(pairs):
    """object_pairs_hook: keep the pairs so duplicates and key order stay visible."""
    return ("__pairs__", pairs)


def find_json_objects(text):
    """All JSON objects (dicts) found anywhere in text, as (start, end, pairs). Scans each '{'; a '{' that does not start a complete valid JSON object (truncated, a template like {"minute": <number>}) is skipped.
    An object is skipped as a whole once found (nested objects are not counted separately)."""
    dec = json.JSONDecoder(object_pairs_hook=_pairs)
    out, i = [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, tuple) and obj and obj[0] == "__pairs__":
            out.append((i, end, obj[1]))
            i = end
        else:
            i += 1


def _value(v):
    """Non-negative integer, or a string of ASCII digits only. Returns (int, is_string) or None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return (v, False) if v >= 0 else None
    if isinstance(v, str) and DIGITS_RE.fullmatch(v):
        return int(v), True
    return None


def parse_json_reply(raw):
    """Returns a dict with parsed (bool), minute, hour, order ('minute_first' / 'hour_first' / None), fenced, extra_text, str_number, reason (why unparsed)."""
    t = str(raw)
    res = {"parsed": False, "minute": None, "hour": None, "order": None, "fenced": "```" in t, "extra_text": None, "str_number": None, "reason": None}
    objs = find_json_objects(t)
    if len(objs) != 1:
        res["reason"] = "no_object" if not objs else "several_objects"
        return res
    s, e, pairs = objs[0]
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        res["reason"] = "duplicate_key"
        return res
    if sorted(keys) != ["hour", "minute"]:
        res["reason"] = "keys"
        return res
    d = dict(pairs)
    vm, vh = _value(d["minute"]), _value(d["hour"])
    if vm is None or vh is None:
        res["reason"] = "value"
        return res
    rest = FENCE_RE.sub("", t[:s] + t[e:])
    res.update({"parsed": True, "minute": vm[0], "hour": vh[0], "order": "minute_first" if keys[0] == "minute" else "hour_first",
                "extra_text": bool(rest.strip()), "str_number": bool(vm[1] or vh[1])})
    return res


def label_row(cell, raw, n, h):
    if cell == "A":
        r = SO.label_row("A", raw, n, h)
        r.update({"order": None, "fenced": None, "extra_text": None, "str_number": None, "order_matches": None, "reason": None})
        return r
    p = parse_json_reply(raw)
    s = SO.score_minute(p["minute"] if p["parsed"] else None, n, h)
    hp = None if p["hour"] is None else p["hour"] % 12
    return {"minute_part": p["minute"], "hour_part": p["hour"], "form": p["order"] if p["parsed"] else None, "parsed": s["parsed"], "scored": s["scored"], "minute_ok": s["minute_ok"], "rb": s["rb"],
            "rb_hour_is_N": bool(s["rb"] and hp is not None and hp == n % 12), "rb_hour_is_H": bool(s["rb"] and hp is not None and hp == h % 12),
            "order": p["order"], "fenced": p["fenced"] if p["parsed"] else None, "extra_text": p["extra_text"], "str_number": p["str_number"],
            "order_matches": (p["order"] == REQUESTED_ORDER[cell]) if p["parsed"] else None, "reason": p["reason"]}


# ---------------------------------------------------------------- rule (offline-testable)
def verdict_json(ratios, valid):
    """ratios: {model: {"S2b": r, "S3": r}}; valid: {model: bool}. Returns (verdict, models supporting slot-order, models supporting role-binding)."""
    ok = [m for m in ratios if valid.get(m)]
    so = [m for m in ok if ratios[m]["S2b"] <= SO_MAX and ratios[m]["S3"] >= RB_MIN]
    rb = [m for m in ok if ratios[m]["S2b"] >= RB_MIN and ratios[m]["S3"] >= RB_MIN]
    if len(ok) < 2:
        return "NOT INTERPRETABLE (fewer than 2 models pass the validity conditions)", so, rb
    if len(so) >= 2:
        return "SLOT-ORDER ACCOUNT", so, rb
    if len(rb) >= 2:
        return "ROLE-BINDING ACCOUNT", so, rb
    return "MIXED", so, rb


def smoke_gate_ok(parsed_by_cell):
    return all(v >= SMOKE_MIN for v in parsed_by_cell.values())


PAPER_SENTENCE = {
    "SLOT-ORDER ACCOUNT": "When the minute slot was written first, role errors fell to {a} of cell A's, and when the hour slot was written first they stayed at {b}, so they depend on the order of the answer slots, not only on binding.",
    "ROLE-BINDING ACCOUNT": "Writing the minute slot first did not remove the role errors (minute first {a}, hour first {b} of cell A's), so they do not come from writing the hour slot first.",
    "MIXED": "Mixed: no single reading; both ratios per model: {both}."}


def paper_sentence(v, pct):
    ms = [m for m in MODELS if m in pct]
    a = "/".join(f"{pct[m]['S2b']:.0f}%" for m in ms)
    b = "/".join(f"{pct[m]['S3']:.0f}%" for m in ms)
    both = "; ".join(f"{m} S2b {pct[m]['S2b']:.0f}%, S3 {pct[m]['S3']:.0f}%" for m in ms)
    return PAPER_SENTENCE.get(v, "(not interpretable: no account was tested)").format(a=a, b=b, both=both)


# ---------------------------------------------------------------- run
def _gen(adapter, prompt, max_new):
    return adapter.generate_answer(adapter.build_inputs(None, prompt), max_new_tokens=max_new)


def _row(adapter, cell, lead, n, h, prompt, raw):
    return {"model": adapter.short_name, "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "minute_true": (n % 12) * 5, "max_new_tokens": MAX_NEW[cell], "prompt": prompt, "raw_output": raw}


def prompt_of(cell, lead, n, h):
    return FR.clock_prompt("A", lead, n, h) if cell == "A" else json_prompt(cell, lead, n, h)


def run(model_id, adapter_name, out_dir, smoke):
    import pandas as pd
    from tqdm import tqdm
    from transformers import set_seed
    from adapters import get_adapter, output_dir_for
    set_seed(0)
    assert check_prompts() and FR.check_prompts()
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    t0 = time.time()
    cfg = {"script": "slot_order_json.py", "model": adapter.short_name, "model_id": model_id, "cells": ALL_CELLS, "max_new_tokens": MAX_NEW, "n_keys": 432,
           "dtype": getattr(adapter, "dtype_name", None) or str(getattr(getattr(adapter, "model", None), "dtype", None)),
           "decoding": "greedy, batch size 1; repetition penalty from CLOCK_REP_PENALTY (Qwen 1.0; Gemma and InternVL3 none)",
           "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")}, "tails": {**TAILS, "A": FR.Q_TAIL},
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "reference_A_role_errors": REF_A,
           "code_sha256_16": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16] for f in CODE_FILES if os.path.exists(os.path.join(ROOT, f))}}
    keys = FR.clock_keys()
    sk = [keys[i] for i in np.unique(np.round(np.linspace(0, len(keys) - 1, N_SMOKE)).astype(int))]
    parsed_by_cell, srows = {}, []
    for cell in ALL_CELLS:
        ok = 0
        for lead, n, h in sk:
            p = prompt_of(cell, lead, n, h)
            raw = _gen(adapter, p, MAX_NEW[cell])
            srows.append(_row(adapter, cell, lead, n, h, p, raw))
            ok += int(label_row(cell, raw, n, h)["parsed"])
        parsed_by_cell[cell] = ok
    passed = smoke_gate_ok(parsed_by_cell)
    cfg["smoke_gate"] = {"pass": passed, "parsed_of_10": parsed_by_cell, "rule": f">= {SMOKE_MIN} of {N_SMOKE} per cell"}
    print(f"SMOKE GATE [{adapter.short_name}]: {parsed_by_cell} -> {'PASS' if passed else 'FAIL'}", flush=True)
    pd.DataFrame(srows).to_csv(os.path.join(out_base, "slot_order_json_smoke.csv"), index=False)
    if smoke or not passed:
        cfg["seconds"] = round(time.time() - t0, 1)
        json.dump(cfg, open(os.path.join(out_base, "slot_order_json_run_config" + ("_smoke" if smoke else "") + ".json"), "w"), indent=1)
        if not passed:
            sys.exit("SMOKE GATE FAILED: model skipped (see slot_order_json_run_config.json)")
        return
    rows = []
    for cell in ALL_CELLS:
        for lead, n, h in tqdm(keys, desc=f"{cell} [{adapter.short_name}]"):
            p = prompt_of(cell, lead, n, h)
            rows.append(_row(adapter, cell, lead, n, h, p, _gen(adapter, p, MAX_NEW[cell])))
        pd.DataFrame(rows).to_csv(os.path.join(out_base, "slot_order_json.csv"), index=False)
        print(f"wrote slot_order_json.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, "slot_order_json_run_config.json"), "w"), indent=1)


# ---------------------------------------------------------------- analysis (CPU)
def labels(d, cell):
    import pandas as pd
    return pd.DataFrame([label_row(cell, r.raw_output, int(r.position), int(r.hour)) for r in d.itertuples()])


def summarize_model(df, model, stored_dir):
    out = []
    for cell in ALL_CELLS:
        d = df[df.cell == cell].reset_index(drop=True)
        assert len(d) == 432, (model, cell, len(d))
        L = labels(d, cell)
        row = {"model": model, "cell": cell, "n_keys": 432, "parsed": int(L.parsed.sum()), "parsed_pct": round(100 * L.parsed.mean(), 1), "minute_correct": int(L.minute_ok.sum()),
               "scored_keys": int(L.scored.sum()), "role_errors": int(L.rb.sum()), "stored_A_role_errors": REF_A[model], "parse_ok": bool(L.parsed.mean() >= PARSE_VALID)}
        if cell == "A":
            chk = SO.stored_check(d, model, stored_dir)
            row.update({"rerun_identical_to_stored": chk.get("identical"), "stored_file_role_errors": chk.get("stored_rb")})
        else:
            p = L[L.parsed]
            row.update({"order_minute_first": int((p.order == "minute_first").sum()), "order_hour_first": int((p.order == "hour_first").sum()), "order_matches_requested": int(p.order_matches.sum()),
                        "fenced": int(p.fenced.sum()), "extra_text": int(p.extra_text.sum()), "string_number": int(p.str_number.sum()), "unparsed": int((~L.parsed).sum()),
                        "unparsed_reasons": json.dumps(L[~L.parsed].reason.fillna("none").value_counts().to_dict(), sort_keys=True),
                        "rb_hour_part_is_N": int(L.rb_hour_is_N.sum()), "rb_hour_part_is_H": int(L.rb_hour_is_H.sum())})
        out.append(row)
    return out


def analyze(out_dir, stored_dir=os.path.join("results", "final")):
    import pandas as pd
    base = os.path.join(ROOT, out_dir) if not os.path.isabs(out_dir) else out_dir
    srows = []
    for m in MODELS:
        p = os.path.join(base, m, "slot_order_json.csv")
        if not os.path.exists(p):
            print(f"{m}: slot_order_json.csv NOT FOUND (skipped by the gate or not run)")
            continue
        srows += summarize_model(pd.read_csv(p, keep_default_na=False), m, stored_dir)
    S = pd.DataFrame(srows)
    lines = ["=== SLOT-ORDER FOLLOW-UP WITH JSON ANSWERS (exploratory; role errors of 390 scored keys; denominator = cell A RE-RUN in the same session) ==="]
    ratios, valid, pct = {}, {}, {}
    for m in MODELS:
        d = S[S.model == m] if len(S) else S
        if not len(d):
            lines.append(f"\n{m}: no full run (see the smoke gate in slot_order_json_run_config.json)")
            continue
        a = d[d.cell == "A"].iloc[0]
        ident = a.rerun_identical_to_stored
        lines += [f"\n{m}", f"  A re-run: parsed {a.parsed}/432 ({a.parsed_pct}%)  role errors {a.role_errors}  | stored A role errors {REF_A[m]} (recomputed from the stored file: "
                  f"{int(a.stored_file_role_errors) if a.stored_file_role_errors == a.stored_file_role_errors else 'n/a'})  | replies string-identical to the stored final_clock.csv cell A: "
                  f"{int(ident) if ident == ident and ident is not None else 'stored file not found'}/432" + ("" if int(a.role_errors) == REF_A[m] else "  ** DIFFERS from the stored count; both reported, the re-run is used **")]
        okm = bool(a.parse_ok) and a.role_errors >= MIN_RB_A
        ratios[m] = {}
        for c in CELLS:
            x = d[d.cell == c].iloc[0]
            ratios[m][c] = float(x.role_errors) / a.role_errors if a.role_errors else float("nan")
            okm &= bool(x.parse_ok)
            lines.append(f"  {c}: parsed {x.parsed}/432 ({x.parsed_pct}%)  minute correct {x.minute_correct}  role errors {x.role_errors}/390 = {100 * ratios[m][c]:.1f}% of A re-run ({100 * x.role_errors / REF_A[m]:.1f}% of stored A)"
                         f"  forms: minute-first {x.order_minute_first}, hour-first {x.order_hour_first}, order as requested {x.order_matches_requested}, fenced {x.fenced}, extra text {x.extra_text}, string numbers {x.string_number},"
                         f" unparsed {x.unparsed} {x.unparsed_reasons}  hour value of role errors: =N {int(x.rb_hour_part_is_N)}, =H {int(x.rb_hour_part_is_H)}"
                         + ("" if x.parse_ok else f"  NOT INTERPRETABLE (parsed < {int(100 * PARSE_VALID)}%)"))
        valid[m] = okm
        pct[m] = {c: 100 * ratios[m][c] for c in CELLS}
        if not okm:
            lines.append(f"  -> model not scored (needs parse >= {int(100 * PARSE_VALID)}% in A, S2b and S3, and RB(A re-run) >= {MIN_RB_A})")
    v, so, rb = verdict_json(ratios, valid)
    lines += ["", f"models supporting slot-order (r_S2b <= {int(100 * SO_MAX)}% and r_S3 >= {int(100 * RB_MIN)}%): {so}", f"models supporting role-binding (both >= {int(100 * RB_MIN)}%): {rb}",
              f"VERDICT (rule of the entry): {v}", "PAPER SENTENCE: " + paper_sentence(v, pct)]
    os.makedirs(base, exist_ok=True)
    if len(S):
        S.to_csv(os.path.join(base, "slot_order_json_summary.csv"), index=False)
    open(os.path.join(base, "slot_order_json_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=os.path.join("results", "slot_order_json"))
    ap.add_argument("--smoke", action="store_true", help="run only the 10-key smoke gate and stop")
    ap.add_argument("--stored_dir", default=os.path.join("results", "final"), help="with --analyze: folder of the stored FIN-1 / FIN-2 results (<model>/final_clock.csv)")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out_dir, a.stored_dir)
    else:
        run(a.model_id, a.adapter, a.out_dir, a.smoke)
