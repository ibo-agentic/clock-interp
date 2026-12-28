"""random_draws_test.py -- SO6: ten random-position control draws per key (PREREG_MECHANISM.md fifty-eighth entry; PRE-RUN; EXPLORATORY).

Part a: all-layer random control, original 432 cell A prompts (conversion_test.build_groups), dtype as Table 3 (Qwen fp16, InternVL3-2B FP16, Gemma bf16). Real block = H_all.
Part b: window random control, held-out LW1 prompts, window and dtype as Table 4 (Qwen 24-27 fp16, InternVL3-2B 20-23 bf16, Gemma 20-23 bf16). Real block = H_win.
Cells per part: intact, real, draw0 ... draw9. A draw takes len(H span) random question tokens without replacement (the same rule as E3d / LW1), seed = CRC32("SO6-<part>-<draw>-<lead>-<N>-<H>").
Block code unchanged: mech_lib.greedy_generate_blocked, no KV cache, 24 new tokens. Gate before the cells: lw1.g15_gate.
Every cell is written to its own file when complete; a later session skips complete draws (resume). --deadline stops before a cell that would not fit.
Every session that still has a draw to run first re-runs intact and the real block and compares them with the stored replies (results/so6_reference/so6_stored_replies.csv, made by --make_ref);
each session's comparison is kept in so6_check_<part>.json.
Criterion (per model and part): |mean over the 10 draws of (minute accuracy of the draw - intact)| < 2 points. If the re-run intact agrees with the stored run (first HH:MM) on < 95% of keys,
in any session, the part is not a replication and the criterion is reported but not used. This does not change the confirmatory E3d verdict of InternVL3-2B (not supported).
usage:
  python random_draws_test.py --make_ref
  python random_draws_test.py --model_id <id> --adapter <name> --part a|b [--deadline <unix time>]
  python random_draws_test.py --analyze"""
import argparse
import datetime
import json
import os
import sys
import time
import zlib

import numpy as np

import conversion_test as CT
import lw1 as LW
import mech_e3 as E3
import mech_lib as ML

MODELS = ["qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"]
PARTS = ["a", "b"]
DTYPE = {"a": {"qwen2.5-vl-3b": "float16", "internvl3-2b": "float16", "gemma-3-4b-it": "bfloat16"},
         "b": {"qwen2.5-vl-3b": "float16", "internvl3-2b": "bfloat16", "gemma-3-4b-it": "bfloat16"}}
WINDOWS = {"qwen2.5-vl-3b": (24, 28), "internvl3-2b": (20, 24), "gemma-3-4b-it": (20, 24)}      # Gemma: the window its LW1 discovery chose (results/lw1/.../lw1_run_config.json)
STORED = {"a": ("mech_e3", "e3d_knockout.csv", "H_all"), "b": ("lw1", "lw1_heldout.csv", "H_win")}
N_DRAWS = 10
DRAWS = [f"draw{i}" for i in range(N_DRAWS)]
CELLS = ["intact", "real"] + DRAWS
MAX_NEW = LW.MAX_NEW
MATCH_MIN = 0.95
CRITERION_POINTS = 2.0
OUT_DEFAULT = os.path.join("results", "so6_random_draws")
REF_DEFAULT = os.path.join("results", "so6_reference", "so6_stored_replies.csv")


def keys(part):
    return CT.build_groups() if part == "a" else LW.keys()


def prompt_of(part, lead, n, h):
    return CT.prompt_for(lead, n, h) if part == "a" else LW.heldout_prompt(lead, n, h)


def draw_seed(part, draw, lead, n, h):
    return zlib.crc32(f"SO6-{part}-{draw}-{lead}-{n}-{h}".encode())


def key_positions(part, cell, spans, lead, n, h):
    if cell == "intact":
        return None
    if cell == "real":
        return list(spans["H"])
    rp = E3.rand_positions(spans, len(spans["H"]), draw_seed(part, int(cell[4:]), lead, n, h))
    return None if rp is None else [int(x) for x in rp]


def layers_of(part, cell, model, n_layers):
    if cell == "intact":
        return None
    return (0, n_layers) if part == "a" else WINDOWS[model]


def first_hhmm(raw):
    m = LW.TIME_RE.search(str(raw))
    return (int(m.group(1)), int(m.group(2))) if m else None


def cell_path(out_dir, model, part, cell):
    return os.path.join(out_dir, model, f"so6_cell_{part}_{cell}.csv")


def cell_complete(path, n_keys):
    import pandas as pd
    if not os.path.exists(path):
        return False
    d = pd.read_csv(path, keep_default_na=False)
    return len(d) == n_keys and not d.duplicated(["lead", "N", "H"]).any()


# ---------------------------------------------------------------- stored replies
def make_ref(ref_path, results_dir="results"):
    """One flat csv (model, part, cell, lead, N, H, raw) from the stored E3d and LW1 files, so that it can be uploaded to Kaggle."""
    import pandas as pd
    out = []
    for part in PARTS:
        folder, fname, real = STORED[part]
        for m in MODELS:
            d = pd.read_csv(os.path.join(results_dir, folder, m, fname), keep_default_na=False)
            for cell, src in (("intact", "intact"), ("real", real)):
                x = d[d.cell == src]
                assert len(x) == 432, (part, m, src, len(x))
                out += [{"model": m, "part": part, "cell": cell, "lead": int(r.lead), "N": int(r.N), "H": int(r.H), "raw": r.raw} for r in x.itertuples()]
    os.makedirs(os.path.dirname(ref_path), exist_ok=True)
    pd.DataFrame(out).to_csv(ref_path, index=False)
    return len(out)


def compare_stored(ref_path, out_dir, model, part):
    import pandas as pd
    if not os.path.exists(ref_path):
        return None
    ref = pd.read_csv(ref_path, keep_default_na=False)
    res = {}
    for cell in ("intact", "real"):
        p = cell_path(out_dir, model, part, cell)
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p, keep_default_na=False)
        x = ref[(ref.model == model) & (ref.part == part) & (ref.cell == cell)]
        s = {(int(r.lead), int(r.N), int(r.H)): str(r.raw) for r in x.itertuples()}
        res[cell] = {"of": len(d), "identical": int(sum(str(r.raw) == s.get((r.lead, r.N, r.H)) for r in d.itertuples())),
                     "same_hhmm": int(sum((r.lead, r.N, r.H) in s and first_hhmm(r.raw) == first_hhmm(s[(r.lead, r.N, r.H)]) for r in d.itertuples()))}
    res["replicates"] = bool(res["intact"]["same_hhmm"] >= MATCH_MIN * res["intact"]["of"])
    return res


def read_checks(out_dir, model, part):
    p = os.path.join(out_dir, model, f"so6_check_{part}.json")
    return json.load(open(p)) if os.path.exists(p) else []


# ---------------------------------------------------------------- run
def run(model_id, adapter_name, part, out_dir, ref_path, deadline=None, adapter=None, key_list=None, gen=None):
    import pandas as pd
    if adapter is None:
        from transformers import set_seed
        from adapters import get_adapter
        set_seed(0)
        adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
        model = adapter.short_name
        todo = [c for c in CELLS if not cell_complete(cell_path(out_dir, model, part, c), 432)]
        if not todo:
            print(f"{model} part {part}: all cells already complete")
            return "complete"
        adapter.load(model_id)
        got = str(adapter.model.dtype).replace("torch.", "")
        assert got == DTYPE[part][model], f"{model} part {part} needs {DTYPE[part][model]} (CLOCK_DTYPE), the model is {got}"
    model = adapter.short_name
    gen = gen or ML.greedy_generate_blocked
    ks = key_list or keys(part)
    L = len(adapter.decoder_layers())
    os.makedirs(os.path.join(out_dir, model), exist_ok=True)
    tps = {}
    for k in ks:
        tp = ML.TextPrompt(adapter, prompt_of(part, *k))
        assert tp.spans and tp.spans["H"], f"spans not found for {k}"
        for c in DRAWS:
            rp = key_positions(part, c, tp.spans, *k)
            assert rp is not None and set(rp) <= set(tp.spans["question"]) and not set(rp) & (set(tp.spans["H"]) | set(tp.spans["N"])), f"random positions invalid for {k} {c}"
        tps[k] = tp
    ok, info = LW.g15_gate(adapter, lambda *k: ML.TextPrompt(adapter, prompt_of(part, *k)), (0, L) if part == "a" else WINDOWS[model], smoke=False)
    session = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    json.dump({"pass": bool(ok), **info, "session_utc": session, "model_dtype": str(getattr(adapter.model, "dtype", None)), "n_layers": L},
              open(os.path.join(out_dir, model, f"so6_gate_{part}.json"), "w"), indent=1)
    print(f"G15 gate [{model} part {part}]: {info} -> {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        sys.exit("SO6 GATE FAILED: no cells are run")
    st = ML.BlockState()
    last = 0.0
    draws_left = any(not cell_complete(cell_path(out_dir, model, part, c), len(ks)) for c in DRAWS)
    for cell in CELLS:
        path = cell_path(out_dir, model, part, cell)
        if not cell_complete(path, len(ks)) or (draws_left and cell in ("intact", "real")):     # intact and the real block are re-run in every session that runs a draw
            if deadline is not None and time.time() + 1.2 * last > deadline:
                print(f"INCOMPLETE [{model} part {part}]: stopped before {cell} (time budget); run again to resume", flush=True)
                return "incomplete"
            t0 = time.time()
            rng_layers = layers_of(part, cell, model, L)
            rows = []
            manager = ML.block_attention(adapter, rng_layers, st) if rng_layers else ML.eager_attention(adapter)
            with manager:
                for k in ks:
                    kp = key_positions(part, cell, tps[k].spans, *k)
                    raw = gen(adapter, tps[k].ids, st, key_pos=kp, max_new=MAX_NEW)
                    rows.append({"model": model, "part": part, "cell": cell, "lead": k[0], "N": k[1], "H": k[2], "key_pos": json.dumps(kp) if kp is not None else "", "raw": raw, "session_utc": session})
            pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)                                         # a file exists only when its cell is complete
            last = time.time() - t0
            print(f"  [{model} part {part}] {cell}: saved ({last:.0f}s)", flush=True)
        if cell == "real" and draws_left:
            chk = compare_stored(ref_path, out_dir, model, part)
            checks = read_checks(out_dir, model, part) + [{"session_utc": session, "check": chk}]
            json.dump(checks, open(os.path.join(out_dir, model, f"so6_check_{part}.json"), "w"), indent=1)
            print(f"  stored-reply check [{model} part {part}]: {chk if chk else 'reference file not found'}", flush=True)
    return "complete"


# ---------------------------------------------------------------- analysis (CPU)
def cell_counts(d, part):
    rb = leak = correct = parsed = 0
    for r in d.itertuples():
        s = LW.score(r.raw, int(r.N), int(r.H))
        lab = ML.label_answer(str(r.raw), int(r.H), (int(r.N) % 12) * 5)[0]
        rb += s["rb"]
        parsed += s["parsed"]
        leak += lab == "leak"
        correct += (lab == "correct") if part == "a" else s["minute_ok"]       # as E3d (a) / as LW1 (b)
    return {"n": len(d), "parsed": int(parsed), "role_errors": int(rb), "leaks": int(leak), "minute_correct": int(correct)}


def summarize_part(c):
    """c: {cell: counts}. -> dict of the fixed quantities."""
    i, real = c["intact"], c["real"]
    acc = lambda x: 100 * x["minute_correct"] / x["n"]
    mean_change = float(np.mean([acc(c[d]) - acc(i) for d in DRAWS]))
    out = {k: {"mean": float(np.mean([c[d][k] for d in DRAWS])), "min": min(c[d][k] for d in DRAWS), "max": max(c[d][k] for d in DRAWS)} for k in ("role_errors", "leaks", "minute_correct")}
    out.update({"real_reduction": i["role_errors"] - real["role_errors"], "draws_reaching_real": sum(i["role_errors"] - c[d]["role_errors"] >= i["role_errors"] - real["role_errors"] for d in DRAWS),
                "mean_minute_change_points": mean_change, "control_criterion_met": bool(abs(mean_change) < CRITERION_POINTS)})
    return out


def analyze(out_dir, ref_path):
    import pandas as pd
    lines = ["=== SO6: ten random draws per key (exploratory) ===", "This does not change the original confirmatory verdict of InternVL3-2B (not supported)."]
    srows = []
    for part in PARTS:
        lines.append(f"\n##### part {part}: " + ("all layers, original cell A prompts" if part == "a" else "4-layer window, held-out prompts"))
        for m in MODELS:
            done = [c for c in CELLS if os.path.exists(cell_path(out_dir, m, part, c))]
            if len(done) != len(CELLS):
                lines.append(f"\n{m}: INCOMPLETE ({len(done)} of {len(CELLS)} cells) -> no criterion")
                continue
            c = {}
            for cell in CELLS:
                c[cell] = cell_counts(pd.read_csv(cell_path(out_dir, m, part, cell), keep_default_na=False), part)
                srows.append({"model": m, "part": part, "cell": cell, **c[cell]})
            chk = compare_stored(ref_path, out_dir, m, part)
            lines.append(f"\n{m} ({DTYPE[part][m]})")
            lines.append("  stored-reply check: " + ("reference file not found" if chk is None else
                         "; ".join(f"{k} identical {chk[k]['identical']}/{chk[k]['of']}, same HH:MM {chk[k]['same_hhmm']}/{chk[k]['of']}" for k in ("intact", "real"))))
            for cell in CELLS:
                x = c[cell]
                lines.append(f"  {cell:<7} role errors {x['role_errors']:>4}  leaks {x['leaks']:>4}  minute correct {x['minute_correct']:>4}/{x['n']}  parsed {x['parsed']}")
            s = summarize_part(c)
            for k in ("role_errors", "leaks", "minute_correct"):
                lines.append(f"  draws, {k}: mean {s[k]['mean']:.1f}, range {s[k]['min']}-{s[k]['max']}")
            lines.append(f"  real block removes {s['real_reduction']} role errors; draws reaching that reduction: {s['draws_reaching_real']} of {N_DRAWS}")
            sessions = [x["check"] for x in read_checks(out_dir, m, part)]
            if sessions:
                lines.append(f"  sessions with a stored-reply check: {len(sessions)}; replicating: {sum(bool(x and x['replicates']) for x in sessions)}")
            usable = chk is not None and chk["replicates"] and all(x and x["replicates"] for x in sessions)
            lines.append(f"  mean change in minute accuracy over the draws: {s['mean_minute_change_points']:+.2f} points -> control criterion (< 2) "
                         + (("MET" if s["control_criterion_met"] else "NOT MET") if usable else f"{'met' if s['control_criterion_met'] else 'not met'}, NOT USED (not a replication of the stored run, or no reference)"))
    os.makedirs(out_dir, exist_ok=True)
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(out_dir, "so6_summary.csv"), index=False)
    open(os.path.join(out_dir, "so6_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--part", default=None, choices=PARTS)
    ap.add_argument("--out_dir", default=OUT_DEFAULT)
    ap.add_argument("--ref", default=REF_DEFAULT)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--make_ref", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.make_ref:
        print("wrote", make_ref(a.ref), "rows to", a.ref)
    elif a.analyze:
        analyze(a.out_dir, a.ref)
    else:
        run(a.model_id, a.adapter, a.part, a.out_dir, a.ref, a.deadline)
