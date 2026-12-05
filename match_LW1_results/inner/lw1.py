"""lw1.py -- LW1, layer-window localisation of the role-binding effect on held-out prompts (PREREG_MECHANISM.md thirty-ninth entry; exploratory).
Cell-A wording ("The long minute hand is pointing at the number N, and the short hour hand is pointing at the number H. What time ...") with three NEW
lead-ins (held-out). Block as E3d: from the first generated ':' on, the answer rows cannot attend to the key positions (all heads), only in the stated layers.
Cells on the 432 held-out keys: intact, H_all (H span, all layers), H_win (H span, the window), rand_win (same window, len(H span) random question-token
positions; seed = CRC32 of "LW1-<lead>-<N>-<H>"). Windows: Qwen-3B [24, 28), InternVL3-2B [20, 24) (from the E3d sweep); Gemma-4B: discovery sweep of
4-layer windows on the ORIGINAL cell-A prompts, fewest role-binding errors (F1 definition), ties -> earliest window; then the four cells on held-out prompts.
Gates before any cell: G15 (prompt assertions, random positions inside the question span and disjoint from N/H, empty-block no-op, hook count = window size,
all-layer H block changes log-probs for >= 50% of 6 keys) and a smoke gate (intact on 5 held-out keys, >= 3 parse). Every blocked key set is saved.
Outputs results/lw1/<model>/: lw1_heldout.csv, lw1_discovery.csv (Gemma), lw1_gate.json, lw1_run_config.json. Labels / predictions: analysis/analyze_LW1.py.
usage: python lw1.py --model_id <hf id> --adapter <name> [--out_dir results/lw1] [--smoke]"""
import argparse
import datetime
import json
import os
import re
import sys
import time
import zlib

import numpy as np

import conversion_test as CT
import final_round as FR
from text_only_v2 import LEAD_INS, with_lead_in

LEADS_HELDOUT = ["Read the description below.", "A clock is described in words.", "Here is a description of a clock face."]
WINDOWS = {"qwen2.5-vl-3b": (24, 28), "internvl3-2b": (20, 24)}
DISCOVERY_MODELS = ("gemma-3-4b-it",)
MAX_NEW = 24
TIME_RE = re.compile(r"(\d{1,2})\s*:\s*(\d{2})")


def keys():
    return [(lead, n, h) for lead in range(len(LEADS_HELDOUT)) for n in CT.POSITIONS for h in CT.HOURS]     # 432


def heldout_prompt(lead, n, h):
    return with_lead_in(LEADS_HELDOUT[lead], CT.prompt_for(0, n, h))


def original_prompt(lead, n, h):
    return CT.prompt_for(lead, n, h)


def check_prompts():
    """Thirty-ninth entry, item 2."""
    for ld in LEADS_HELDOUT:
        assert ld not in LEAD_INS, f"lead-in {ld!r} was used before"
        assert not re.search(r"\d", ld) and "number" not in ld and "What time" not in ld
    for lead, n, h in keys():
        p = heldout_prompt(lead, n, h)
        body = p[len(LEADS_HELDOUT[lead]) + 1:]
        assert p.startswith(LEADS_HELDOUT[lead] + " ")
        assert body == FR.clock_prompt("A", 0, n, h) == CT.prompt_for(0, n, h), "hand clauses differ from cell A"
        assert f"The long minute hand is pointing at the number {n}, and the short hour hand is pointing at the number {h}." in body
    assert len(keys()) == 432
    return True


def windows_for(L):
    return [(s, min(s + 4, L)) for s in range(0, L, 4)]


def score(raw, n, h):
    """F1 definition (twenty-ninth entry item 3): parsed, scored (not excluded), rb, minute_ok, swap."""
    m = TIME_RE.search(str(raw))
    truth = (n % 12) * 5
    excluded = (n % 12 == h % 12) or (h == truth)
    if not m:
        return dict(parsed=False, scored=not excluded, rb=False, minute_ok=False, swap=False, hour_ok=False)
    ph, pm = int(m.group(1)), int(m.group(2))
    rb = (not excluded) and pm != truth and pm in ((h % 12) * 5, h)
    return dict(parsed=True, scored=not excluded, rb=rb, minute_ok=pm == truth, swap=rb and ph % 12 == n % 12, hour_ok=ph % 12 == h % 12)


def choose_window(disc_rows):
    """Fewest RB over scored keys; ties -> earliest (smallest start)."""
    counts = {}
    for r in disc_rows:
        w = (r["start"], r["end"])
        counts.setdefault(w, 0)
        counts[w] += int(score(r["raw"], r["N"], r["H"])["rb"])
    best = min(counts.items(), key=lambda kv: (kv[1], kv[0][0]))
    return best[0], counts


def rand_positions(spans, k, lead, n, h):
    pool = spans["question"]
    if len(pool) < k:
        return None
    rng = np.random.default_rng(zlib.crc32(f"LW1-{lead}-{n}-{h}".encode()))
    return sorted(int(x) for x in rng.choice(pool, size=k, replace=False))


def gen_blocked(adapter, ids, st, key_pos):
    import mech_lib as ML
    return ML.greedy_generate_blocked(adapter, ids, st, key_pos=key_pos, max_new=MAX_NEW)


def g15_gate(adapter, prompts, window, smoke):
    """Thirty-ninth entry, item 9 (iii); (i) and (ii) are checked by the caller."""
    import torch
    import mech_lib as ML
    L = len(adapter.decoder_layers())
    ks = keys()
    sel = ks[:3] if smoke else ks[:: len(ks) // 6][:6]
    st = ML.BlockState()
    empty_diff, changed, count_ok = 0.0, 0, True
    s, e = window
    for k in sel:
        tp = prompts(*k)
        with ML.eager_attention(adapter):
            base = torch.log_softmax(ML.forward_logits(adapter, tp.ids)[0, -1].float().cpu(), -1)
        st.q_start, st.key_pos, st.calls = tp.P - 1, torch.zeros(0, dtype=torch.long), 0
        with ML.block_attention(adapter, window, st):
            x = torch.log_softmax(ML.forward_logits(adapter, tp.ids)[0, -1].float().cpu(), -1)
        empty_diff = max(empty_diff, float((x - base).abs().max()))
        st.q_start, st.key_pos, st.calls = tp.P - 1, torch.as_tensor(tp.spans["H"], dtype=torch.long), 0
        with ML.block_attention(adapter, window, st):
            ML.forward_logits(adapter, tp.ids)
        count_ok &= (st.calls == e - s)
        st.q_start, st.key_pos, st.calls = tp.P - 1, torch.as_tensor(tp.spans["H"], dtype=torch.long), 0
        with ML.block_attention(adapter, (0, L), st):
            y = torch.log_softmax(ML.forward_logits(adapter, tp.ids)[0, -1].float().cpu(), -1)
        changed += int(float((y - base).abs().max()) > 0.01)
    st.q_start = st.key_pos = None
    ok = empty_diff < 1e-3 and count_ok and changed >= 0.5 * len(sel)
    return ok, {"empty_block_max_diff_nats": empty_diff, "hook_count_equals_window": bool(count_ok), "all_layer_block_changed": f"{changed}/{len(sel)}", "window": list(window)}


def run(model_id, adapter_name, out_dir, smoke, adapter=None, gen=None, window_override=None):
    import pandas as pd
    import mech_lib as ML
    from adapters import get_adapter, output_dir_for
    assert check_prompts()
    if adapter is None:
        from transformers import set_seed
        set_seed(0)
        adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
        adapter.load(model_id)
    gen = gen or gen_blocked
    out = output_dir_for(out_dir, adapter)
    os.makedirs(out, exist_ok=True)
    sfx = "_smoke" if smoke else ""
    L = len(adapter.decoder_layers())
    t0 = time.time()
    cache = {}

    def tp_of(kind):
        def f(lead, n, h):
            k = (kind, lead, n, h)
            if k not in cache:
                cache[k] = ML.TextPrompt(adapter, (heldout_prompt if kind == "heldout" else original_prompt)(lead, n, h))
            return cache[k]
        return f
    held, orig = tp_of("heldout"), tp_of("original")
    ks = keys()
    run_keys = ks[:: max(1, len(ks) // 6)][:6] if smoke else ks
    # G15 (ii): spans and random positions for every held-out key
    rpos = {}
    for k in ks:
        tp = held(*k)
        assert tp.spans and tp.spans["H"] and tp.spans["N"], f"spans not found for {k}"
        rp = rand_positions(tp.spans, len(tp.spans["H"]), *k)
        assert rp is not None and set(rp) <= set(tp.spans["question"]) and not (set(rp) & (set(tp.spans["H"]) | set(tp.spans["N"]))), f"random positions invalid for {k}"
        rpos[k] = rp
    cfg = {"script": "lw1.py", "model": adapter.short_name, "model_id": model_id, "n_layers": L, "max_new_tokens": MAX_NEW, "smoke": smoke,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "leads_heldout": LEADS_HELDOUT, "prompt_check": "passed", "random_positions_check": "passed"}
    # window (fixed, or discovery for Gemma)
    disc_rows = []
    if window_override is not None:
        window = tuple(window_override)
    elif adapter.short_name in WINDOWS:
        window = WINDOWS[adapter.short_name]
    elif adapter.short_name in DISCOVERY_MODELS:
        window = None
    else:
        raise SystemExit(f"no window defined for {adapter.short_name}")
    gate_window = window if window is not None else windows_for(L)[0]
    ok, info = g15_gate(adapter, held, gate_window, smoke)
    st = ML.BlockState()
    sm = []
    with ML.eager_attention(adapter):
        for k in ks[:: len(ks) // 5][:5]:
            sm.append(gen(adapter, held(*k).ids, st, None))
    n_parse = sum(bool(TIME_RE.search(str(r))) for r in sm)
    gate = {"G15": {"pass": bool(ok), **info}, "smoke": {"pass": n_parse >= 3, "parsed": f"{n_parse}/5", "replies": sm}}
    json.dump(gate, open(os.path.join(out, f"lw1_gate{sfx}.json"), "w"), indent=1)
    print(f"G15 gate: {info} -> {'PASS' if ok else 'FAIL'}; smoke gate: {n_parse}/5 parsed -> {'PASS' if n_parse >= 3 else 'FAIL'}", flush=True)
    if not (ok and n_parse >= 3):
        json.dump({**cfg, "gate": gate}, open(os.path.join(out, f"lw1_run_config{sfx}.json"), "w"), indent=1)
        sys.exit("LW1 GATE FAILED: no cells are run")

    def cell_rows(kind, tps, cell, rng_layers, keyfn):
        rows = []
        manager = ML.block_attention(adapter, rng_layers, st) if rng_layers else ML.eager_attention(adapter)
        with manager:
            for k in (run_keys if kind == "heldout" or smoke else ks):
                tp = tps(*k)
                kp = keyfn(k, tp)
                raw = gen(adapter, tp.ids, st, kp)
                rows.append({"prompt_set": kind, "cell": cell, "start": rng_layers[0] if rng_layers else -1, "end": rng_layers[1] if rng_layers else -1,
                             "lead": k[0], "N": k[1], "H": k[2], "key_pos": json.dumps(kp) if kp is not None else "", "raw": raw})
        print(f"  {kind} {cell} {rng_layers}: done, elapsed {time.time() - t0:.0f}s", flush=True)
        return rows

    if window is None:                      # Gemma-4B discovery on the ORIGINAL prompts
        for w in windows_for(L):
            disc_rows += cell_rows("original", orig, f"H_win{w[0]}-{w[1]}", w, lambda k, tp: list(tp.spans["H"]))
            pd.DataFrame(disc_rows).to_csv(os.path.join(out, f"lw1_discovery{sfx}.csv"), index=False)
        window, counts = choose_window(disc_rows)
        cfg["discovery_rb_per_window"] = {f"{a}-{b}": c for (a, b), c in counts.items()}
        print(f"discovery: RB per window {cfg['discovery_rb_per_window']} -> chosen {window}", flush=True)
    cfg["window"] = list(window)
    rows = []
    for cell, rng_layers, keyfn in (("intact", None, lambda k, tp: None),
                                    ("H_all", (0, L), lambda k, tp: list(tp.spans["H"])),
                                    ("H_win", window, lambda k, tp: list(tp.spans["H"])),
                                    ("rand_win", window, lambda k, tp: rpos[k])):
        rows += cell_rows("heldout", held, cell, rng_layers, keyfn)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"lw1_heldout{sfx}.csv"), index=False)
    cfg["seconds"] = round(time.time() - t0, 1)
    cfg["gate"] = gate
    json.dump(cfg, open(os.path.join(out, f"lw1_run_config{sfx}.json"), "w"), indent=1)
    print(f"wrote lw1_heldout{sfx}.csv ({len(rows)} rows) to {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out_dir", default=os.path.join("results", "lw1"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model_id, a.adapter, a.out_dir, a.smoke)
