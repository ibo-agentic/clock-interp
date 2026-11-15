"""Offline check (no model): the new --d_mode n_only only ADDS a cell list; full/min/smoke cell lists are identical to the pre-change code (mech_e3 before 2026-11-14,
kept in the test via its source text), and summarize_d returns without touching files in n_only mode.   usage: python tests/test_dcells_n_only.py"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mech_e3 as E  # noqa: E402

L = 34


def ctx(mode, smoke=False):
    return types.SimpleNamespace(L=L, smoke=smoke, args=types.SimpleNamespace(d_mode=mode), out="__nonexistent__")


def old_cells(mode, smoke):
    # pre-change logic, copied verbatim from the committed version
    if smoke:
        return [("intact", "none", None), ("H_all", "H", (0, L)), ("H_late", "H", (L // 2, L)), ("random_all", "random", (0, L)), ("N_all", "N", (0, L))]
    cells = [("intact", "none", None), ("H_all", "H", (0, L)), ("random_all", "random", (0, L))]
    if mode == "full":
        cells += [("N_all", "N", (0, L))]
        cells += [(f"H_win{s}-{min(s + 4, L)}", "H", (s, min(s + 4, L))) for s in range(0, L, 4)]
        cells += [(f"H_cum{s}-end", "H", (s, L)) for s in range(4, L, 4)]
    return cells


for mode in ("full", "min"):
    assert E.d_cells(ctx(mode)) == old_cells(mode, False), mode
    assert E.d_cells(ctx(mode, smoke=True)) == old_cells(mode, True), mode
assert E.d_cells(ctx("n_only")) == [("intact", "none", None), ("N_all", "N", (0, L))]
assert E.summarize_d(ctx("n_only")) is None            # returns before reading any file
print("OK: full/min/smoke cell lists unchanged; n_only = [intact, N_all]; summarize_d is a no-op in n_only mode")
