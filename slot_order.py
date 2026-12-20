"""slot_order.py -- slot-order test (PREREG_MECHANISM.md, the entry drafted 2026-12-21; PRE-RUN; EXPLORATORY; text only, no image).

Question: is the role error tied to the ORDER in which the two answer slots are written (hour slot before minute slot), or to binding two named numbers to their roles?
Cell A (minute hand first, "the number N", then "What time does the clock show? Answer only in HH:MM format.");  stored role-error counts are the cross-check
(Qwen2.5-VL-3B 42, InternVL3-2B 117, Gemma-3-4B 143 of 390 scored keys; FIN-1 / FIN-2) is also RE-RUN in the same session (default; --no_a switches it off) and the re-run is the denominator. Only the final question changes in S1 / S2:
  S1 (minute only)        "How many minutes past the hour does the clock show? Answer with a number only."          -> the answer has no hour slot
  S2 (minute slot first)  "What time does the clock show? Answer only in the form 'M minutes past H'."             -> the minute slot is written BEFORE the hour slot
The clock sentence, the 432 keys (3 lead-ins x N 1-12 x H 1-12), the lead-ins, greedy decoding, repetition penalty 1.0 (Qwen; Gemma and InternVL3 ship none) and the 42-key exclusion
(390 scored keys) are those of final_round.py / lw1.score. Prompts: final_round.CLOCK_T["A"] with only the question replaced. Models are loaded and called exactly as in final_round.py.

Scoring: the minute part of the reply is turned into a synthetic "01:MM" and passed to lw1.score, so truth, exclusion and the role-error rule are lw1's:
  role error = scored key, minute != 5 x (N mod 12), minute in (5 x (H mod 12), H).   Unparsed = not a role error (parse rates are reported; a cell below 90% parsed is NOT INTERPRETABLE).
  S1 minute part: an HH:MM reply -> its MM; otherwise the first integer of the reply.
  S2 minute part (fixed in the entry): "M minutes past H" -> M;  "H o'clock" or "o'clock" -> 0;  "M minutes to H" -> 60 - M;  "quarter past H" -> 15, "quarter to H" -> 45, "half past H" -> 30.
     A reply in HH:MM form is unparsed for the primary count and is reported as a sensitivity count. The hour part is descriptive ("to" forms: H - 1).

Rule (written before any run): per model, ratio_S1 = RB(S1) / RB(A rerun) and ratio_S2 = RB(S2) / RB(A rerun); the stored counts 42 / 117 / 143 are reported next to it, string-identity of the A re-run replies vs results/final/<model>/final_clock.csv cell A is reported.
  "slot-order account"   : both ratios <= 30% in >= 2 of the 3 models.
  "role-binding account" : both ratios >= 50% in >= 2 of the 3 models.
  otherwise              : "mixed".
  Models with an uninterpretable cell (parsed < 80% of 432, the bar of the 29th and 40th entries, or RB(A rerun) < 20) count for neither account; with fewer than 2 interpretable models the verdict is NOT INTERPRETABLE.
Smoke gate: 10 keys per cell; every cell must parse in >= 5 of 10 (at least half, as in the LA1 and WD1 gates; amendment to the fifty-second entry) or the model is skipped (recorded in the run config; nonzero exit).

usage:
  python slot_order.py --model_id <hf id> --adapter <name> [--out_dir results/slot_order] [--smoke] [--no_a]
  python slot_order.py --analyze [--out_dir results/slot_order] [--stored_dir results/final]        (CPU; reads every <out_dir>/<model>/slot_order.csv, writes the summary, report and verdict)"""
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
from text_only_v2 import LEAD_INS, with_lead_in
from textnorm import normalize_reply

ROOT = os.path.dirname(os.path.abspath(__file__))
TAIL_S1 = "How many minutes past the hour does the clock show? Answer with a number only."
TAIL_S2 = "What time does the clock show? Answer only in the form 'M minutes past H'."
TAILS = {"S1": TAIL_S1, "S2": TAIL_S2}
CELLS = ["S1", "S2"]
assert FR.CLOCK_T["A"].endswith(FR.Q_TAIL)
A_SENTENCE = FR.CLOCK_T["A"][: -len(FR.Q_TAIL)]            # "The long minute hand ... number {H}. "
REF_A = {"qwen2.5-vl-3b": 42, "internvl3-2b": 117, "gemma-3-4b-it": 143}     # cell A role errors of 390 (FIN-1 / FIN-2), fixed in the rule
MODELS = list(REF_A)
MAX_NEW = 32
N_SMOKE, SMOKE_MIN = 10, 5
PARSE_VALID = 0.80          # 29th entry item 9 "parse rate >= 80% in every text cell"; 40th entry item 8 "parse rate >= 80% in A'' and B''"
MIN_RB_A = 20               # a model is scored only if RB(A) >= 20 (32nd entry item 5: "scored for small models with RB(A) >= 20 and parse >= 80%"; 40th entry item 6)
SO_MAX, RB_MIN = 0.30, 0.50
CODE_FILES = ["slot_order.py", "final_round.py", "lw1.py", "conversion_test.py", "order_generality.py", "text_only_v2.py", "textnorm.py", "adapters.py"]

HHMM_RE = LW.TIME_RE                                        # (\d{1,2})\s*:\s*(\d{2})
INT_RE = re.compile(r"\d{1,3}")


# ---------------------------------------------------------------- prompts
def slot_prompt(cell, lead, n, h):
    return with_lead_in(LEAD_INS[lead], A_SENTENCE.format(N=n, H=h) + TAILS[cell])


def check_prompts():
    """S1 / S2 differ from the stored cell A prompt ONLY in the final question, for every key."""
    keys = FR.clock_keys()
    assert len(keys) == 432
    for lead, n, h in keys:
        a = FR.clock_prompt("A", lead, n, h)
        for cell, tail in TAILS.items():
            p = slot_prompt(cell, lead, n, h)
            assert p == a.replace(FR.Q_TAIL, tail, 1) and p != a, (cell, lead, n, h)
            assert p.count(f"the number {n},") == 1 and p.count(f"the number {h}.") == 1
    return True


# ---------------------------------------------------------------- parsers (offline-testable)
def parse_s1(raw):
    """Returns (minute, form) with form in {"hhmm", "int"}; (None, None) if no number."""
    t = normalize_reply(str(raw))
    m = HHMM_RE.search(t)
    if m:
        return int(m.group(2)), "hhmm"
    m = INT_RE.search(t)
    return (int(m.group(0)), "int") if m else (None, None)


_NUM = r"(\d{1,3})"
_H = r"(?:\s+(?:the\s+)?(?:hour\s+)?(\d{1,2})\b)?"
PAST_RE = re.compile(_NUM + r"\s*minutes?\s+past" + _H, re.I)
TO_RE = re.compile(_NUM + r"\s*minutes?\s+(?:to|before|till|until)" + _H, re.I)
QUARTER_RE = re.compile(r"\bquarter\s+(past|to)" + _H, re.I)
HALF_RE = re.compile(r"\bhalf\s+past" + _H, re.I)
OCLOCK_RE = re.compile(r"(?:(\d{1,2})\s*)?o['\u2019`]?\s*clock", re.I)
MPAST_RE = PAST_RE      # kept for the name used elsewhere


def _h(g):
    return int(g) if g else None


def parse_s2(raw, allow_hhmm=False):
    """Returns (minute, hour_part, form). Forms (fixed in the entry): mpast "M minutes past H" -> M; mto "M minutes to H" -> 60 - M (1 <= M <= 59; hour part H - 1);
    quarter_past 15, quarter_to 45 (hour part H - 1), half_past 30; oclock "H o'clock" / "o'clock" -> 0. HH:MM -> unparsed unless allow_hhmm (sensitivity). (None, None, None) if unparsed.
    The earliest match in the reply wins when several forms occur."""
    t = normalize_reply(str(raw))
    cands = []
    for rx, kind in ((PAST_RE, "mpast"), (TO_RE, "mto"), (QUARTER_RE, "quarter"), (HALF_RE, "half_past"), (OCLOCK_RE, "oclock")):
        m = rx.search(t)
        if m:
            cands.append((m.start(), kind, m))
    for _, kind, m in sorted(cands, key=lambda c: c[0]):
        if kind == "mpast":
            return int(m.group(1)), _h(m.group(2)), "mpast"
        if kind == "mto":
            mm = int(m.group(1))
            if 1 <= mm <= 59:
                hh = _h(m.group(2))
                return 60 - mm, (None if hh is None else (hh - 1 if hh > 1 else 12)), "mto"
            continue
        if kind == "quarter":
            hh = _h(m.group(2))
            if m.group(1).lower() == "past":
                return 15, hh, "quarter_past"
            return 45, (None if hh is None else (hh - 1 if hh > 1 else 12)), "quarter_to"
        if kind == "half_past":
            return 30, _h(m.group(1)), "half_past"
        return 0, _h(m.group(1)), "oclock"
    if allow_hhmm:
        m = HHMM_RE.search(t)
        if m:
            return int(m.group(2)), int(m.group(1)), "hhmm"
    return None, None, None


def score_minute(minute, n, h):
    """lw1.score on a synthetic 'HH:MM' (hour 01, unused): truth, 42-key exclusion and the role-error rule are exactly lw1's. Minutes above 99 are clipped to 99 (never a target or the truth)."""
    if minute is None:
        return LW.score("", n, h)
    return LW.score(f"01:{min(int(minute), 99):02d}", n, h)


def label_row(cell, raw, n, h):
    """Per-reply labels. S2 also carries the sensitivity parse (HH:MM allowed) and the hour part (descriptive)."""
    if cell == "A":          # the stored cell A definition: lw1.score on the raw reply (first HH:MM)
        s = LW.score(raw, n, h)
        return {"minute_part": None, "hour_part": None, "form": "hhmm" if s["parsed"] else None, "parsed": s["parsed"], "scored": s["scored"], "minute_ok": s["minute_ok"], "rb": s["rb"],
                "rb_hour_is_N": False, "rb_hour_is_H": False, "parsed_sens": s["parsed"], "rb_sens": s["rb"]}
    if cell == "S1":
        minute, form = parse_s1(raw)
        hour_part, minute_sens = None, minute
    else:
        minute, hour_part, form = parse_s2(raw)
        minute_sens = parse_s2(raw, allow_hhmm=True)[0]
    s = score_minute(minute, n, h)
    ss = score_minute(minute_sens, n, h)
    hp = None if hour_part is None else hour_part % 12
    return {"minute_part": minute, "hour_part": hour_part, "form": form, "parsed": s["parsed"], "scored": s["scored"], "minute_ok": s["minute_ok"], "rb": s["rb"],
            "rb_hour_is_N": bool(s["rb"] and hp is not None and hp == n % 12), "rb_hour_is_H": bool(s["rb"] and hp is not None and hp == h % 12),
            "parsed_sens": ss["parsed"], "rb_sens": ss["rb"]}


# ---------------------------------------------------------------- rule (offline-testable)
def verdict(ratios, valid):
    """ratios: {model: {"S1": r, "S2": r}} (fractions of cell A's role errors); valid: {model: bool}. Returns (verdict string, models for each account)."""
    ok = [m for m in ratios if valid.get(m)]
    so = [m for m in ok if ratios[m]["S1"] <= SO_MAX and ratios[m]["S2"] <= SO_MAX]
    rb = [m for m in ok if ratios[m]["S1"] >= RB_MIN and ratios[m]["S2"] >= RB_MIN]
    if len(ok) < 2:
        return "NOT INTERPRETABLE (fewer than 2 models pass the parse-rate validity condition)", so, rb
    if len(so) >= 2:
        return "SLOT-ORDER ACCOUNT", so, rb
    if len(rb) >= 2:
        return "ROLE-BINDING ACCOUNT", so, rb
    return "MIXED", so, rb


def smoke_gate_ok(parsed_by_cell):
    """parsed_by_cell: {cell: number parsed of N_SMOKE}. Pass only if every cell parses in >= SMOKE_MIN of N_SMOKE."""
    return all(v >= SMOKE_MIN for v in parsed_by_cell.values())


# ---------------------------------------------------------------- run
def _gen(adapter, prompt, max_new):
    return adapter.generate_answer(adapter.build_inputs(None, prompt), max_new_tokens=max_new)


def _row(adapter, cell, lead, n, h, prompt, raw):
    return {"model": adapter.short_name, "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "minute_true": (n % 12) * 5, "prompt": prompt, "raw_output": raw}


def run(model_id, adapter_name, out_dir, max_new, smoke, with_a=True):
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
    cells = (["A"] if with_a else []) + CELLS
    cfg = {"script": "slot_order.py", "model": adapter.short_name, "model_id": model_id, "cells": cells, "max_new_tokens": max_new, "n_keys": 432,
           "dtype": getattr(adapter, "dtype_name", None) or str(getattr(getattr(adapter, "model", None), "dtype", None)),
           "decoding": "greedy, batch size 1; repetition penalty from CLOCK_REP_PENALTY (Qwen 1.0; Gemma and InternVL3 none)",
           "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")}, "tails": {**TAILS, "A": FR.Q_TAIL},
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "reference_A_role_errors": REF_A,
           "code_sha256_16": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16] for f in CODE_FILES if os.path.exists(os.path.join(ROOT, f))}}

    def prompt_of(cell, lead, n, h):
        return FR.clock_prompt("A", lead, n, h) if cell == "A" else slot_prompt(cell, lead, n, h)

    keys = FR.clock_keys()
    sk = [keys[i] for i in np.unique(np.round(np.linspace(0, len(keys) - 1, N_SMOKE)).astype(int))]
    parsed_by_cell, srows = {}, []
    for cell in cells:
        ok = 0
        for lead, n, h in sk:
            p = prompt_of(cell, lead, n, h)
            raw = _gen(adapter, p, max_new)
            srows.append(_row(adapter, cell, lead, n, h, p, raw))
            ok += int(label_row(cell, raw, n, h)["parsed"])
        parsed_by_cell[cell] = ok
    passed = smoke_gate_ok(parsed_by_cell)
    cfg["smoke_gate"] = {"pass": passed, "parsed_of_10": parsed_by_cell, "rule": f">= {SMOKE_MIN} of {N_SMOKE} per cell"}
    print(f"SMOKE GATE [{adapter.short_name}]: {parsed_by_cell} -> {'PASS' if passed else 'FAIL'}", flush=True)
    pd.DataFrame(srows).to_csv(os.path.join(out_base, "slot_order_smoke.csv"), index=False)
    if smoke or not passed:
        cfg["seconds"] = round(time.time() - t0, 1)
        json.dump(cfg, open(os.path.join(out_base, "slot_order_run_config" + ("_smoke" if smoke else "") + ".json"), "w"), indent=1)
        if not passed:
            sys.exit("SMOKE GATE FAILED: model skipped (see slot_order_run_config.json)")
        return
    rows = []
    for cell in cells:
        for lead, n, h in tqdm(keys, desc=f"{cell} [{adapter.short_name}]"):
            p = prompt_of(cell, lead, n, h)
            rows.append(_row(adapter, cell, lead, n, h, p, _gen(adapter, p, max_new)))
        pd.DataFrame(rows).to_csv(os.path.join(out_base, "slot_order.csv"), index=False)
        print(f"wrote slot_order.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, "slot_order_run_config.json"), "w"), indent=1)


# ---------------------------------------------------------------- analysis (CPU)
def pd_labels(d, cell):
    import pandas as pd
    return pd.DataFrame([label_row(cell, r.raw_output, int(r.position), int(r.hour)) for r in d.itertuples()])


def stored_check(df_a, model, stored_dir):
    """Cell A re-run vs the stored final_clock.csv cell A: string-identical replies (same lead_in_id, position, hour) and the stored role-error count (recomputed from the stored replies)."""
    import pandas as pd
    p = os.path.join(stored_dir if os.path.isabs(stored_dir) else os.path.join(ROOT, stored_dir), model, "final_clock.csv")
    if not os.path.exists(p):
        return {"stored_file": "NOT FOUND", "identical": None, "stored_rb": None}
    st = pd.read_csv(p, keep_default_na=False)
    st = st[st.cell == "A"]
    m = df_a.merge(st[["lead_in_id", "position", "hour", "raw_output"]], on=["lead_in_id", "position", "hour"], suffixes=("", "_stored"))
    ident = int((m.raw_output.astype(str) == m.raw_output_stored.astype(str)).sum())
    return {"stored_file": p, "n_matched": int(len(m)), "identical": ident, "stored_rb": int(pd_labels(st.reset_index(drop=True), "A").rb.sum())}


def summarize_model(df, model, stored_dir):
    out, chk = [], {}
    cells = [c for c in ["A"] + CELLS if (df.cell == c).any()]
    for cell in cells:
        d = df[(df.cell == cell)].reset_index(drop=True)
        assert len(d) == 432, (model, cell, len(d))
        L = pd_labels(d, cell)
        rb = int(L.rb.sum())
        row = {"model": model, "cell": cell, "n_keys": 432, "parsed": int(L.parsed.sum()), "parsed_pct": round(100 * L.parsed.mean(), 1), "minute_correct": int(L.minute_ok.sum()),
               "scored_keys": int(L.scored.sum()), "role_errors": rb, "stored_A_role_errors": REF_A[model],
               "parse_ok": bool(L.parsed.mean() >= PARSE_VALID), "parsed_with_hhmm_sens": int(L.parsed_sens.sum()), "role_errors_with_hhmm_sens": int(L.rb_sens.sum()),
               "form_counts": json.dumps(L.form.fillna("none").value_counts().to_dict(), sort_keys=True)}
        if cell == "S2":
            row.update({"rb_hour_part_is_N": int(L.rb_hour_is_N.sum()), "rb_hour_part_is_H": int(L.rb_hour_is_H.sum())})
        if cell == "A":
            chk = stored_check(d, model, stored_dir)
            row.update({"rerun_identical_to_stored": chk.get("identical"), "stored_file_role_errors": chk.get("stored_rb")})
        out.append(row)
    return out


PAPER_SENTENCE = {
    "ROLE-BINDING ACCOUNT": "Asking for the minute alone or first did not remove the role errors (S1 {s1}, S2 {s2} of cell A's), so they do not come from writing the hour slot first.",
    "SLOT-ORDER ACCOUNT": "Asking for the minute alone or first removed most role errors, so they depend on the order of the answer slots, not only on binding.",
    "MIXED": "Mixed: no single reading; both ratios per model: {both}."}


def paper_sentence(v, ratios_pct):
    ms = [m for m in MODELS if m in ratios_pct]
    s1 = "/".join(f"{ratios_pct[m]['S1']:.0f}%" for m in ms)
    s2 = "/".join(f"{ratios_pct[m]['S2']:.0f}%" for m in ms)
    both = "; ".join(f"{m} S1 {ratios_pct[m]['S1']:.0f}%, S2 {ratios_pct[m]['S2']:.0f}%" for m in ms)
    return PAPER_SENTENCE.get(v, "(not interpretable: no sentence)").format(s1=s1, s2=s2, both=both)


def analyze(out_dir, stored_dir=os.path.join("results", "final")):
    import pandas as pd
    base = os.path.join(ROOT, out_dir) if not os.path.isabs(out_dir) else out_dir
    srows = []
    for m in MODELS:
        p = os.path.join(base, m, "slot_order.csv")
        if not os.path.exists(p):
            print(f"{m}: slot_order.csv NOT FOUND (skipped by the gate or not run)")
            continue
        srows += summarize_model(pd.read_csv(p, keep_default_na=False), m, stored_dir)
    S = pd.DataFrame(srows)
    lines = ["=== SLOT-ORDER TEST (exploratory; role errors of 390 scored keys; denominator = cell A RE-RUN in the same session) ==="]
    ratios, valid, pct = {}, {}, {}
    for m in MODELS:
        d = S[S.model == m] if len(S) else S
        if not len(d) or not (d.cell == "A").any():
            continue
        a = d[d.cell == "A"].iloc[0]
        lines.append(f"\n{m}")
        lines.append(f"  A re-run: parsed {a.parsed}/432 ({a.parsed_pct}%)  role errors {a.role_errors}  | stored A role errors {REF_A[m]} (recomputed from the stored file: {int(a.stored_file_role_errors) if a.stored_file_role_errors == a.stored_file_role_errors else 'n/a'})"
                     f"  | replies string-identical to the stored final_clock.csv cell A: {int(a.rerun_identical_to_stored) if a.rerun_identical_to_stored == a.rerun_identical_to_stored and a.rerun_identical_to_stored is not None else 'stored file not found'}/432"
                     + ("" if int(a.role_errors) == REF_A[m] else "  ** DIFFERS from the stored count; both reported, the re-run is used **"))
        okm = bool(a.parse_ok) and a.role_errors >= MIN_RB_A
        ratios[m] = {}
        for c in CELLS:
            x = d[d.cell == c].iloc[0]
            ratios[m][c] = float(x.role_errors) / a.role_errors if a.role_errors else float("nan")
            okm &= bool(x.parse_ok)
            lines.append(f"  {c}: parsed {x.parsed}/432 ({x.parsed_pct}%)  minute correct {x.minute_correct}  role errors {x.role_errors}/390 = {100 * ratios[m][c]:.1f}% of A re-run ({100 * x.role_errors / REF_A[m]:.1f}% of stored A)"
                         f"  [HH:MM-sensitivity: parsed {x.parsed_with_hhmm_sens}, role errors {x.role_errors_with_hhmm_sens}]  forms {x.form_counts}"
                         + (f"  hour part of role errors: =N {int(x.rb_hour_part_is_N)}, =H {int(x.rb_hour_part_is_H)}" if c == "S2" else "")
                         + ("" if x.parse_ok else f"  NOT INTERPRETABLE (parsed < {int(100 * PARSE_VALID)}%)"))
        valid[m] = okm
        pct[m] = {c: 100 * ratios[m][c] for c in CELLS}
        if not okm:
            lines.append(f"  -> model not scored (needs parse >= {int(100 * PARSE_VALID)}% in A, S1, S2 and RB(A re-run) >= {MIN_RB_A})")
    v, so, rb = verdict(ratios, valid)
    lines += ["", f"models with both ratios <= {int(100 * SO_MAX)}%: {so}", f"models with both ratios >= {int(100 * RB_MIN)}%: {rb}", f"VERDICT (rule of the entry): {v}",
              "PAPER SENTENCE: " + paper_sentence(v, pct)]
    os.makedirs(base, exist_ok=True)
    if len(S):
        S.to_csv(os.path.join(base, "slot_order_summary.csv"), index=False)
    open(os.path.join(base, "slot_order_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=os.path.join("results", "slot_order"))
    ap.add_argument("--max_new_tokens", type=int, default=MAX_NEW)
    ap.add_argument("--smoke", action="store_true", help="run only the 10-key smoke gate and stop")
    ap.add_argument("--no_a", action="store_true", help="do NOT re-run cell A in the same session (default: A is re-run and is the denominator of the ratios)")
    ap.add_argument("--stored_dir", default=os.path.join("results", "final"), help="with --analyze: folder of the stored FIN-1 / FIN-2 results (<model>/final_clock.csv)")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out_dir, a.stored_dir)
    else:
        run(a.model_id, a.adapter, a.out_dir, a.max_new_tokens, a.smoke, not a.no_a)
