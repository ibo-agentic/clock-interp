"""recency_test.py -- recency test, SO3 (PREREG_MECHANISM.md, fifty-fifth entry; PRE-RUN; EXPLORATORY; text only, no image).

In cell A the hour number H is the last number mentioned, so "copy the most recent number into the minute slot" could explain the role errors. A third number K (a room number) is added:
  A        re-run, unchanged (the denominator; string-identity check against the stored cell A)
  K_end    <cell A sentence> The clock is in room number K. <unchanged final question>
  K_start  The clock is in room number K. <cell A sentence> <unchanged final question>   (controls for the extra sentence itself)
The lead-in comes first in every cell. Same 432 keys, same 3 lead-ins, greedy, batch size 1, 32 new tokens in every cell.

K (assign_k): one per key (lead, N, H), the same in K_end and K_start, stored in the CSV (also on the cell A rows, where it is not shown). From 1..12; never 6 or 12; never N or H; never N-1 or N+1 (circular);
K and 5*(K mod 12) both differ from the true minute, from H and from 5*(H mod 12). Seed 0, spread as evenly as possible (counts of the values differ by at most 1).

Labels (390 scored keys, lw1.score): H-error = the usual role error; K-error = the minute slot is K or 5*(K mod 12). The two cannot overlap (by the K rules). Cell A K-errors = the chance count.

Rule (per model):
  not interpretable : parse < 80% in any cell, or < 20 H-errors in the cell A re-run (or smoke gate failed: no full run)
  extra sentence    : K_start H-errors < 50% of cell A -> "EXTRA SENTENCE CHANGES THE BEHAVIOUR", counts for neither account
  recency           : (K_end K-errors - cell A K-errors) > K_end H-errors
  role              : K_end H-errors >= 50% of cell A AND (K_end K-errors - cell A K-errors) <= 10% of cell A's H-errors
  otherwise         : mixed
Overall: an account holds if >= 2 of 3 models support it; otherwise MIXED; NOT INTERPRETABLE if fewer than 2 models can be interpreted.

usage:
  python recency_test.py --model_id <hf id> --adapter <name> [--out_dir results/recency] [--smoke]
  python recency_test.py --analyze [--out_dir results/recency] [--stored_dir results/final]"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from collections import deque

import numpy as np

import final_round as FR
import lw1 as LW
import slot_order as SO
import slot_order_json as SJ
from text_only_v2 import LEAD_INS, with_lead_in

ROOT = os.path.dirname(os.path.abspath(__file__))
ROOM = "The clock is in room number {K}. "
CELLS = ["K_end", "K_start"]
ALL_CELLS = ["A"] + CELLS
MAX_NEW = 32
SEED = 0
K_VALUES = [k for k in range(1, 13) if k not in (6, 12)]
MODELS = SJ.MODELS
REF_A = SJ.REF_A
N_SMOKE, SMOKE_MIN = SJ.N_SMOKE, SJ.SMOKE_MIN
PARSE_VALID, MIN_RB_A = SJ.PARSE_VALID, SJ.MIN_RB_A
EXTRA_MIN, ROLE_MIN_H, ROLE_MAX_K = 0.50, 0.50, 0.10
CODE_FILES = ["recency_test.py", "slot_order_json.py", "slot_order.py", "final_round.py", "lw1.py", "conversion_test.py", "order_generality.py", "text_only_v2.py", "textnorm.py", "adapters.py"]


# ---------------------------------------------------------------- K
def valid_ks(n, h):
    truth = (n % 12) * 5
    near_n = {(n - 2) % 12 + 1, n, n % 12 + 1}                          # N-1, N, N+1 on the 1..12 circle
    banned = {truth, h, (h % 12) * 5}
    return [k for k in K_VALUES if k != h and k not in near_n and k not in banned and (k % 12) * 5 not in banned]


def _hash(*parts):
    return hashlib.sha256("|".join(str(p) for p in (SEED,) + parts).encode()).hexdigest()


def assign_k():
    """{(lead, n, h): K}. Deterministic on every platform (sha256 order, no library random generator). Greedy (fewest candidates first, least used value), then augmenting paths until the value counts differ by <= 1."""
    keys = FR.clock_keys()
    cand = {key: valid_ks(key[1], key[2]) for key in keys}
    assert all(cand.values()), "a key has no valid K"
    order = sorted(keys, key=lambda key: (len(cand[key]), _hash(*key)))
    count, out = {k: 0 for k in K_VALUES}, {}
    for key in order:
        k = min(cand[key], key=lambda v: (count[v], _hash(*key, v)))
        out[key] = k
        count[k] += 1
    while max(count.values()) - min(count.values()) > 1:
        moved = False
        for src in sorted(K_VALUES, key=lambda v: (-count[v], v)):
            prev, q = {src: None}, deque([src])
            while q and not moved:
                v = q.popleft()
                for key in order:
                    if out[key] != v:
                        continue
                    for w in cand[key]:
                        if w in prev:
                            continue
                        prev[w] = (v, key)
                        if count[w] <= count[src] - 2:
                            node = w
                            while prev[node] is not None:
                                parent, moved_key = prev[node]
                                out[moved_key] = node
                                node = parent
                            count[src] -= 1
                            count[w] += 1
                            moved = True
                            break
                        q.append(w)
                    if moved:
                        break
            if moved:
                break
        if not moved:
            break                                                       # already as even as the constraints allow
    return out


# ---------------------------------------------------------------- prompts
def prompt_of(cell, lead, n, h, k):
    if cell == "A":
        return FR.clock_prompt("A", lead, n, h)
    sentence, room = SO.A_SENTENCE.format(N=n, H=h), ROOM.format(K=k)
    body = sentence + room if cell == "K_end" else room + sentence
    return with_lead_in(LEAD_INS[lead], body + FR.Q_TAIL)


def check_prompts():
    """K_end / K_start are the stored cell A prompt with exactly the room sentence inserted (before the final question / before the cell A sentence, after the lead-in). All 432 keys."""
    ks = assign_k()
    assert len(ks) == 432
    for (lead, n, h), k in ks.items():
        a = FR.clock_prompt("A", lead, n, h)
        room, sentence = ROOM.format(K=k), SO.A_SENTENCE.format(N=n, H=h)
        assert prompt_of("A", lead, n, h, k) == a
        assert prompt_of("K_end", lead, n, h, k) == a.replace(FR.Q_TAIL, room + FR.Q_TAIL, 1) != a, ("K_end", lead, n, h)
        assert prompt_of("K_start", lead, n, h, k) == a.replace(sentence, room + sentence, 1) != a, ("K_start", lead, n, h)
    return True


# ---------------------------------------------------------------- labels (offline-testable)
def label_row(raw, n, h, k):
    s = LW.score(raw, n, h)
    m = LW.TIME_RE.search(str(raw))
    pm = int(m.group(2)) if m else None
    kerr = bool(s["scored"] and pm is not None and pm != (n % 12) * 5 and pm in (k, (k % 12) * 5))
    copy = bool(s["rb"] and s["hour_ok"])
    return {"parsed": s["parsed"], "scored": s["scored"], "minute_ok": s["minute_ok"], "hour_ok": s["hour_ok"], "h_err": s["rb"], "k_err": kerr,
            "swap": s["swap"], "copy": copy, "h_other_hour": bool(s["rb"] and not s["swap"] and not copy)}


# ---------------------------------------------------------------- rule (offline-testable)
def model_verdict(c):
    """c: parsed = {cell: n of 432}, h = {cell: H-errors}, k = {cell: K-errors}. Returns 'not_interpretable' / 'extra_sentence' / 'recency' / 'role' / 'mixed'."""
    a = c["h"]["A"]
    if any(c["parsed"][cell] / 432 < PARSE_VALID for cell in ALL_CELLS) or a < MIN_RB_A:
        return "not_interpretable"
    if c["h"]["K_start"] < EXTRA_MIN * a:
        return "extra_sentence"
    excess = c["k"]["K_end"] - c["k"]["A"]
    if excess > c["h"]["K_end"]:
        return "recency"
    if c["h"]["K_end"] >= ROLE_MIN_H * a and excess <= ROLE_MAX_K * a + 1e-9:
        return "role"
    return "mixed"


def overall_verdict(per_model):
    """per_model: {model: model_verdict result}; a model that is missing counts as not interpretable."""
    ok = [m for m, v in per_model.items() if v != "not_interpretable"]
    if len(ok) < 2:
        return "NOT INTERPRETABLE (fewer than 2 models can be interpreted)"
    if sum(v == "recency" for v in per_model.values()) >= 2:
        return "RECENCY ACCOUNT"
    if sum(v == "role" for v in per_model.values()) >= 2:
        return "ROLE ACCOUNT"
    return "MIXED"


VERDICT_TEXT = {"not_interpretable": "NOT INTERPRETABLE", "extra_sentence": "EXTRA SENTENCE CHANGES THE BEHAVIOUR (counts for neither account)",
                "recency": "supports the RECENCY account", "role": "supports the ROLE account", "mixed": "MIXED"}


# ---------------------------------------------------------------- run
def _row(adapter, cell, lead, n, h, k, prompt, raw):
    return {"model": adapter.short_name, "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "K": k, "minute_true": (n % 12) * 5, "max_new_tokens": MAX_NEW, "prompt": prompt, "raw_output": raw}


def run(model_id, adapter_name, out_dir, smoke):
    import pandas as pd
    from tqdm import tqdm
    from transformers import set_seed
    from adapters import get_adapter, output_dir_for
    set_seed(0)
    assert check_prompts() and FR.check_prompts()
    ks = assign_k()
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    t0 = time.time()
    cfg = {"script": "recency_test.py", "model": adapter.short_name, "model_id": model_id, "cells": ALL_CELLS, "max_new_tokens": MAX_NEW, "n_keys": 432, "k_seed": SEED,
           "k_counts": {str(v): sum(1 for x in ks.values() if x == v) for v in K_VALUES},
           "dtype": getattr(adapter, "dtype_name", None) or str(getattr(getattr(adapter, "model", None), "dtype", None)),
           "model_dtype": str(getattr(getattr(adapter, "model", None), "dtype", None)),
           "decoding": "greedy, batch size 1; repetition penalty from CLOCK_REP_PENALTY (Qwen 1.0; Gemma and InternVL3 none)",
           "env": {e: os.environ.get(e) for e in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")}, "room_sentence": ROOM,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "reference_A_role_errors": REF_A,
           "code_sha256_16": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16] for f in CODE_FILES if os.path.exists(os.path.join(ROOT, f))}}
    keys = FR.clock_keys()
    sk = [keys[i] for i in np.unique(np.round(np.linspace(0, len(keys) - 1, N_SMOKE)).astype(int))]
    parsed_by_cell, srows = {}, []
    for cell in ALL_CELLS:
        ok = 0
        for lead, n, h in sk:
            k = ks[(lead, n, h)]
            p = prompt_of(cell, lead, n, h, k)
            raw = SJ._gen(adapter, p, MAX_NEW)
            srows.append(_row(adapter, cell, lead, n, h, k, p, raw))
            ok += int(label_row(raw, n, h, k)["parsed"])
        parsed_by_cell[cell] = ok
    passed = SJ.smoke_gate_ok(parsed_by_cell)
    cfg["smoke_gate"] = {"pass": passed, "parsed_of_10": parsed_by_cell, "rule": f">= {SMOKE_MIN} of {N_SMOKE} per cell"}
    print(f"SMOKE GATE [{adapter.short_name}]: {parsed_by_cell} -> {'PASS' if passed else 'FAIL'}", flush=True)
    pd.DataFrame(srows).to_csv(os.path.join(out_base, "recency_smoke.csv"), index=False)
    if smoke or not passed:
        cfg["seconds"] = round(time.time() - t0, 1)
        json.dump(cfg, open(os.path.join(out_base, "recency_run_config" + ("_smoke" if smoke else "") + ".json"), "w"), indent=1)
        if not passed:
            sys.exit("SMOKE GATE FAILED: model skipped (see recency_run_config.json)")
        return
    rows = []
    for cell in ALL_CELLS:
        for lead, n, h in tqdm(keys, desc=f"{cell} [{adapter.short_name}]"):
            k = ks[(lead, n, h)]
            p = prompt_of(cell, lead, n, h, k)
            rows.append(_row(adapter, cell, lead, n, h, k, p, SJ._gen(adapter, p, MAX_NEW)))
        pd.DataFrame(rows).to_csv(os.path.join(out_base, "recency.csv"), index=False)
        print(f"wrote recency.csv ({len(rows)} rows)  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, "recency_run_config.json"), "w"), indent=1)


# ---------------------------------------------------------------- analysis (CPU)
def labels(d):
    import pandas as pd
    return pd.DataFrame([label_row(r.raw_output, int(r.position), int(r.hour), int(r.K)) for r in d.itertuples()])


def summarize_model(df, model, stored_dir):
    ks = assign_k()
    out = []
    for cell in ALL_CELLS:
        d = df[df.cell == cell].reset_index(drop=True)
        assert len(d) == 432, (model, cell, len(d))
        got = {(int(r.lead_in_id), int(r.position), int(r.hour)): int(r.K) for r in d.itertuples()}
        assert got == ks, (model, cell, "the K column differs from assign_k()")
        L = labels(d)
        row = {"model": model, "cell": cell, "n_keys": 432, "parsed": int(L.parsed.sum()), "parsed_pct": round(100 * L.parsed.mean(), 1), "scored_keys": int(L.scored.sum()),
               "h_errors": int(L.h_err.sum()), "full_swaps": int(L.swap.sum()), "one_way_copies": int(L["copy"].sum()), "h_errors_other_hour": int(L.h_other_hour.sum()),
               "k_errors": int(L.k_err.sum()), "minute_correct": int(L.minute_ok.sum()), "hour_correct": int(L.hour_ok.sum())}
        if cell == "A":
            chk = SO.stored_check(d, model, stored_dir)
            row.update({"rerun_identical_to_stored": chk.get("identical"), "stored_file_role_errors": chk.get("stored_rb")})
        out.append(row)
    return out


def analyze(out_dir, stored_dir=os.path.join("results", "final")):
    import pandas as pd
    base = os.path.join(ROOT, out_dir) if not os.path.isabs(out_dir) else out_dir
    srows = []
    for m in MODELS:
        p = os.path.join(base, m, "recency.csv")
        if not os.path.exists(p):
            print(f"{m}: recency.csv NOT FOUND (skipped by the gate or not run)")
            continue
        srows += summarize_model(pd.read_csv(p, keep_default_na=False), m, stored_dir)
    S = pd.DataFrame(srows)
    lines = ["=== RECENCY TEST (exploratory; H-errors and K-errors of 390 scored keys; accuracy and parse of 432 keys; denominator = cell A RE-RUN in the same session) ==="]
    per = {}
    for m in MODELS:
        d = S[S.model == m] if len(S) else S
        if not len(d):
            per[m] = "not_interpretable"
            lines.append(f"\n{m}: no full run -> NOT INTERPRETABLE (see the smoke gate in recency_run_config.json)")
            continue
        by = {r.cell: r for r in d.itertuples()}
        a = by["A"]
        ident, stored_rb = a.rerun_identical_to_stored, a.stored_file_role_errors
        lines += [f"\n{m}", f"  A re-run vs stored cell A: replies string-identical {int(ident) if ident == ident and ident is not None else 'stored file not found'}/432; "
                            f"H-errors {a.h_errors} (stored count {REF_A[m]}; recomputed from the stored file: {int(stored_rb) if stored_rb == stored_rb and stored_rb is not None else 'n/a'})"
                            + ("" if int(a.h_errors) == REF_A[m] else "  ** DIFFERS from the stored count; both reported, the re-run is used **")]
        for cell in ALL_CELLS:
            x = by[cell]
            lines.append(f"  {cell:<8} parsed {x.parsed}/432 ({x.parsed_pct}%)  H-errors {x.h_errors} (full swaps {x.full_swaps}, one-way copies {x.one_way_copies}, other hour slot {x.h_errors_other_hour})  "
                         f"K-errors {x.k_errors}{' (chance: K not shown)' if cell == 'A' else ''}  minute correct {x.minute_correct}  hour correct {x.hour_correct}")
        c = {"parsed": {cell: int(by[cell].parsed) for cell in ALL_CELLS}, "h": {cell: int(by[cell].h_errors) for cell in ALL_CELLS}, "k": {cell: int(by[cell].k_errors) for cell in ALL_CELLS}}
        per[m] = model_verdict(c)
        lines.append(f"  K_end K-errors minus chance: {c['k']['K_end'] - c['k']['A']}; K_end H-errors: {c['h']['K_end']}  -> {VERDICT_TEXT[per[m]]}")
    lines += ["", "per model: " + "; ".join(f"{m} {VERDICT_TEXT[v]}" for m, v in per.items()), f"VERDICT (rule of the entry): {overall_verdict(per)}"]
    os.makedirs(base, exist_ok=True)
    if len(S):
        S.to_csv(os.path.join(base, "recency_summary.csv"), index=False)
    open(os.path.join(base, "recency_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=os.path.join("results", "recency"))
    ap.add_argument("--smoke", action="store_true", help="run only the 10-key smoke gate and stop")
    ap.add_argument("--stored_dir", default=os.path.join("results", "final"), help="with --analyze: folder of the stored FIN-1 / FIN-2 results (<model>/final_clock.csv)")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.out_dir, a.stored_dir)
    else:
        run(a.model_id, a.adapter, a.out_dir, a.smoke)
