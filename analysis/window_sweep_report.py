"""window_sweep_report.py (CPU only; POST HOC, EXPLORATORY; PREREG_MECHANISM.md forty-fifth to forty-seventh and fiftieth entries).
Match rule (fiftieth entry): the no-block replies of a model's FIRST sweep run must be identical as strings to the stored LW1 no-block replies on 411 or more of
432 keys; otherwise that model's sweep is not used (nothing is joined, no window table).
Reads the sweep parts (results/window_sweep_parts/<tag>/<model>/), joins them per model (Gemma has two parts), writes the files named in the entry into
results/window_sweep/<model>/ (pilot files are not touched), re-derives every number from the per-key replies with lw1.score, and prints one table per model.
usage (repo root):  python analysis/window_sweep_report.py
                    python analysis/window_sweep_report.py --test_on_pilot      (code test: pilot replies as a pretend k=4 result; nothing is written)"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

import lw1 as LW  # noqa: E402

MODELS = {"qwen2.5-vl-3b": (36, (24, 28)), "internvl3-2b": (28, (20, 24)), "gemma-3-4b-it": (34, (20, 24))}      # layers, LW1 band
KS, KEY = (1, 2, 4, 6, 8), ["lead", "N", "H"]
MIN_MATCH = 411      # fiftieth entry: at least 95% of 432 keys


def read(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"raw": str, "key_pos": str})


def expected_starts(model, k):
    L = MODELS[model][0]
    s = [x for x in range(0, L - k + 1, 2)]
    return [x for x in s if 14 <= x <= 28] if model == "gemma-3-4b-it" else s


def score(rows):
    """Per-key lw1.score of one cell, indexed by (lead, N, H)."""
    assert not rows.duplicated(KEY).any() and len(rows) == 432, f"{len(rows)} rows in a cell (432 expected)"
    return pd.DataFrame([{**{c: int(getattr(r, c)) for c in KEY}, **LW.score(r.raw, int(r.N), int(r.H))} for r in rows.itertuples()]).set_index(KEY).sort_index()


def summary(cell, base):
    a, b = score(cell), score(base)
    return {"role_errors": int(a.rb.sum()), "minute_acc": float(a.minute_ok.mean()),
            "correct_to_wrong": int((b.minute_ok.astype(bool) & ~a.minute_ok.astype(bool)).sum()),
            "wrong_to_correct": int((~b.minute_ok.astype(bool) & a.minute_ok.astype(bool)).sum())}


def same_replies(a, b):
    x, y = (d.set_index(KEY).sort_index().raw for d in (a, b))
    return int((x == y).sum())


def match_count(model, base):
    """Keys (of 432) whose no-block reply is identical, as a string, to the stored LW1 no-block reply."""
    st = read(os.path.join(ROOT, "results", "lw1", model, "lw1_heldout.csv"))
    st = st[st.cell == "intact"]
    for d in (base, st):
        assert len(d) == 432 and not d.duplicated(KEY).any(), f"{model}: {len(d)} no-block rows (432 expected)"
    assert set(map(tuple, base[KEY].values.tolist())) == set(map(tuple, st[KEY].values.tolist())), f"{model}: different keys"
    return same_replies(base, st)


def verdict(n):
    head = f"match {n}/432 ({100 * n / 432:.1f}%): "
    return head + ("sweep USED" if n >= MIN_MATCH else "sweep NOT USED (only 4-layer windows tested)")


def first_run(parts):
    """The part that started first (date_utc of its run config; a resumed part carries the date of its last start)."""
    return min(parts, key=lambda p: json.load(open(os.path.join(p, "sweep_run_config.json")))["date_utc"])


def print_model(model, disc, held, base_rows, ks):
    """disc: per-key discovery rows; held: per-key held-out rows with columns k, cell."""
    band = MODELS[model][1]
    base = summary(base_rows, base_rows)
    print(f"\n=== {model} (held-out, 432 keys; role errors of 390 scored; minute accuracy and damage of 432) ===")
    print(f"no block: role errors {base['role_errors']}, minute accuracy {100 * base['minute_acc']:.1f}%")
    print("  k | chosen layers | discovery role errors | window: role errors  removed  minute acc  damage  repaired | random words: role errors  removed  minute acc  damage")
    for k in ks:
        win = held[(held.k == k) & (held.cell == "H_win")]
        rnd = held[(held.k == k) & (held.cell == "rand_win")]
        s, e = int(win.start.iloc[0]), int(win.end.iloc[0])
        d = disc[(disc.start == s) & (disc.end == e)] if disc is not None else None
        d_rb = str(int(score(d).rb.sum())) if d is not None else "-"
        w, r = summary(win, base_rows), summary(rnd, base_rows)
        rem = lambda v: f"{100 * (base['role_errors'] - v) / base['role_errors']:.1f}%" if base["role_errors"] else "-"
        print(f"  {k} | [{s},{e}){'':<7} | {d_rb:>21} | {w['role_errors']:>19}  {rem(w['role_errors']):>7}  {100 * w['minute_acc']:>9.1f}%  {w['correct_to_wrong']:>6}  {w['wrong_to_correct']:>8} |"
              f" {r['role_errors']:>25}  {rem(r['role_errors']):>7}  {100 * r['minute_acc']:>9.1f}%  {r['correct_to_wrong']:>6}")
    if 4 in ks:
        s = int(held[(held.k == 4) & (held.cell == "H_win")].start.iloc[0])
        print(f"best k=4 window [{s},{s + 4}) {'EQUALS' if (s, s + 4) == band else 'DIFFERS FROM'} the LW1 band [{band[0]},{band[1]})")


def lw1_comparison(model, held, base_rows, ks):
    """Forty-fifth entry item 9 (descriptive): key-by-key against the stored LW1 replies."""
    path = os.path.join(ROOT, "results", "lw1", model, "lw1_heldout.csv")
    st = read(path)
    print(f"  identical to stored LW1 replies: no block {same_replies(base_rows, st[st.cell == 'intact'])}/432", end="")
    if 4 in ks:
        win = held[(held.k == 4) & (held.cell == "H_win")]
        if (int(win.start.iloc[0]), int(win.end.iloc[0])) == MODELS[model][1]:
            rnd = held[(held.k == 4) & (held.cell == "rand_win")]
            print(f", k=4 window {same_replies(win, st[st.cell == 'H_win'])}/432, k=4 random words {same_replies(rnd, st[st.cell == 'rand_win'])}/432", end="")
    print()


def merge(model, parts):
    """Join the parts of one model, check completeness and the selection rule, return (discovery replies, held-out replies, baseline rows, ks)."""
    disc, held, bases, ks, tables, helds = [], [], [], [], [], []
    for p in parts:
        gate = json.load(open(os.path.join(p, "gate.json")))
        assert gate["G15"]["pass"] and gate["smoke"]["pass"], f"gate failed in {p}"
        part_ks = json.load(open(os.path.join(p, "ws_ks.json")))["ks"]
        assert not set(part_ks) & set(ks), f"k repeated across parts: {part_ks}"
        ks += part_ks
        disc.append(read(os.path.join(p, "sweep_discovery_replies.csv")))
        h = read(os.path.join(p, "sweep_heldout_replies.csv"))
        bases.append(h[h.k == 0])
        held.append(h[h.k != 0])
        tables.append(pd.read_csv(os.path.join(p, "sweep_discovery.csv")))
        helds.append(pd.read_csv(os.path.join(p, "sweep_heldout.csv")))
    base = bases[0]
    for other in bases[1:]:
        n = same_replies(base, other)
        print(f"{model}: no-block baseline identical across parts: {n}/432")
        assert n == 432, "the parts have different no-block baselines: do not join them without looking"
    disc, held = pd.concat(disc, ignore_index=True), pd.concat(held, ignore_index=True)
    table = pd.concat(tables, ignore_index=True).sort_values(["k", "start"])
    heldt = pd.concat([helds[0]] + [t[t.k != 0] for t in helds[1:]], ignore_index=True).sort_values("k", kind="stable")
    ks = sorted(ks)
    for k in ks:
        assert sorted(table[table.k == k].start) == expected_starts(model, k), f"{model} k={k}: discovery starts incomplete or unexpected"
        rb = {s: int(score(disc[(disc.start == s) & (disc.end == s + k)]).rb.sum()) for s in expected_starts(model, k)}
        assert all(rb[r.start] == r.role_errors for r in table[table.k == k].itertuples()), f"{model} k={k}: discovery table differs from the replies"
        best = min((v, s) for s, v in rb.items())[1]                       # fewest discovery role errors, ties -> earliest start
        for cell in ("H_win", "rand_win"):
            x = held[(held.k == k) & (held.cell == cell)]
            assert len(x) == 432 and set(x.start) == {best} and set(x.end) == {best + k}, f"{model} k={k} {cell}: not the window chosen on discovery"
            t = heldt[(heldt.k == k) & (heldt.cell == cell)].iloc[0]
            got = summary(x, base)
            assert t.role_errors == got["role_errors"] and t.correct_to_wrong == got["correct_to_wrong"] and abs(t.minute_acc - got["minute_acc"]) < 1e-9, f"{model} k={k} {cell}: held-out table differs"
    out = os.path.join(ROOT, "results", "window_sweep", model)
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "sweep_discovery.csv"), index=False)
    heldt.to_csv(os.path.join(out, "sweep_heldout.csv"), index=False)
    disc.to_csv(os.path.join(out, "sweep_discovery_replies.csv"), index=False)
    pd.concat([base, held], ignore_index=True).to_csv(os.path.join(out, "sweep_heldout_replies.csv"), index=False)
    for i, p in enumerate(parts):
        tag = os.path.basename(os.path.dirname(p))
        for src, dst in (("gate.json", f"sweep_gate_{tag}.json"), ("sweep_run_config.json", f"sweep_run_config_{tag}.json")):
            with open(os.path.join(p, src), "rb") as a, open(os.path.join(out, dst), "wb") as b:
                b.write(a.read())
    return disc, held, base, ks


def test_on_pilot():
    path = os.path.join(ROOT, "results", "window_sweep", "qwen2.5-vl-3b", "pilot_replies.csv")
    p = read(path)
    p = p[p["mode"] == "reuse"]
    base = p[p.cell == "intact"]
    held = p[p.cell.isin(["H_win", "rand_win"])].assign(k=4)
    print("CODE TEST on the pilot replies: window [24,28) is the LW1 band, NOT a window chosen by the sweep. Not a result.")
    print_model("qwen2.5-vl-3b", None, held, base, [4])
    lw1_comparison("qwen2.5-vl-3b", held, base, [4])
    got = (summary(base, base)["role_errors"], summary(held[held.cell == "H_win"], base)["role_errors"], summary(held[held.cell == "rand_win"], base)["role_errors"])
    assert got == (49, 16, 49), f"expected the LW1 counts (49, 16, 49), got {got}"
    print("matches the published LW1 counts 49 / 16 / 49: PASS")
    n = match_count("qwen2.5-vl-3b", base)
    print("match rule on the pilot no-block replies:", verdict(n))
    for want in (432, 411, 410, 0):                       # boundary: replies altered on purpose
        x = base.copy()
        x.loc[x.index[:432 - want], "raw"] = x.raw.iloc[:432 - want] + " "
        got = match_count("qwen2.5-vl-3b", x)
        assert got == want and verdict(got).endswith("sweep USED") == (want >= 411), (want, got, verdict(got))
        print(f"  altered copy: {verdict(got)}")
    print("match rule boundary 411 / 410: PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_on_pilot", action="store_true")
    ap.add_argument("--parts_dir", default=os.path.join(ROOT, "results", "window_sweep_parts"))
    a = ap.parse_args()
    if a.test_on_pilot:
        return test_on_pilot()
    for model in MODELS:
        parts = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(a.parts_dir, "*", model, "sweep_heldout.csv")))
        if not parts:
            print(f"\n=== {model}: no sweep results yet ===")
            continue
        first = first_run(parts)
        tag = os.path.basename(os.path.dirname(first))
        h = read(os.path.join(first, "sweep_heldout_replies.csv"))
        n = match_count(model, h[h.k == 0])
        if n < MIN_MATCH:
            print(f"\n=== {model}: {verdict(n)} -- no-block replies of its first run ({tag}) match the stored LW1 replies on fewer than {MIN_MATCH} keys (fiftieth entry)")
            continue
        print(f"\n{model}: {verdict(n)} [first run: {tag}]")
        have = sorted(k for p in parts for k in json.load(open(os.path.join(p, "ws_ks.json")))["ks"])
        missing = sorted(set(KS) - set(have))
        if missing:
            print(f"\n=== {model}: INCOMPLETE, k = {missing} missing; not joined ===")
            continue
        disc, held, base, ks = merge(model, parts)
        print_model(model, disc, held, base, ks)
        lw1_comparison(model, held, base, ks)
        if model == "gemma-3-4b-it":
            print("  Gemma-3-4B: only starts 14-28 were run (forty-sixth entry); 'best' means best within that range.")


if __name__ == "__main__":
    main()
