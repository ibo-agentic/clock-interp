"""window_sweep.py -- window-size sweep of the LW1 block (POST HOC, EXPLORATORY; PREREG_MECHANISM.md forty-fifth and forty-sixth entries). lw1.py is imported, not edited.
Discovery = ORIGINAL cell-A prompts (432 keys); held-out = the LW1 lead-ins (432 keys). k in {1,2,4,6,8}, start stride 2.
Shared-prefix reuse: the tokens up to and including the first ':' are generated once per key without a block (same loop as mech_lib.greedy_generate_blocked),
and every cell continues from there. The block starts at that ':' in the original loop too, so the blocked forwards get identical inputs.
usage:
  python window_sweep.py --stage pilot --model_id Qwen/Qwen2.5-VL-3B-Instruct --adapter qwen2.5-vl-3b
  python window_sweep.py --stage sweep --model_id <id> --adapter <name> --reuse yes|no [--start_min 14 --start_max 28]
Outputs: <out_dir>/<model>/ ."""
import argparse
import datetime
import json
import os
import platform
import time

import lw1 as LW

KS = (1, 2, 4, 6, 8)
STRIDE = 2
PILOT_CELLS = ("intact", "H_all", "H_win", "rand_win")      # the held-out cells LW1 stored


def starts_for(L, k, start_min=None, start_max=None):
    return [s for s in range(0, L - k + 1, STRIDE) if (start_min is None or s >= start_min) and (start_max is None or s <= start_max)]


def prefix_of(adapter, ids, max_new=LW.MAX_NEW):
    """Unblocked greedy tokens up to and including the first token that brings in ':'. Returns (tokens, colon_index or None, finished)."""
    import torch
    import mech_lib as ML
    tok = adapter.processor.tokenizer
    cur, gen = ids.clone(), []
    with torch.no_grad():
        for _ in range(max_new):
            nxt = int(ML.forward_logits(adapter, cur)[:, -1, :].argmax(-1))
            if nxt == tok.eos_token_id or nxt in getattr(tok, "all_special_ids", []):
                return gen, None, True
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device=cur.device)], dim=1)
            text = tok.decode(gen, skip_special_tokens=True)
            if ":" in text:
                i = next(i for i in range(len(gen)) if ":" in tok.decode(gen[:i + 1], skip_special_tokens=True))
                return gen, i, bool(LW.TIME_RE.search(text)) or len(gen) >= max_new
            if LW.TIME_RE.search(text):
                return gen, None, True
    return gen, None, True


def resume(adapter, ids, state, key_pos, pre, max_new=LW.MAX_NEW):
    """Continue from prefix_of(); same stop rules and block positions as mech_lib.greedy_generate_blocked."""
    import torch
    import mech_lib as ML
    tok = adapter.processor.tokenizer
    prefix, colon, finished = pre
    gen = list(prefix)
    if finished:
        return tok.decode(gen, skip_special_tokens=True).strip()
    P = ids.shape[1]
    state.q_start, state.key_pos = None, (None if key_pos is None else torch.as_tensor(key_pos, dtype=torch.long))
    if key_pos is not None:
        ML.guard_block(key_pos, P)
        state.q_start = P + colon
    cur = torch.cat([ids, torch.tensor([gen], device=ids.device)], dim=1)
    with torch.no_grad():
        for _ in range(max_new - len(gen)):
            nxt = int(ML.forward_logits(adapter, cur)[:, -1, :].argmax(-1))
            if nxt == tok.eos_token_id or nxt in getattr(tok, "all_special_ids", []):
                break
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device=cur.device)], dim=1)
            if LW.TIME_RE.search(tok.decode(gen, skip_special_tokens=True)):
                break
    state.q_start = None
    return tok.decode(gen, skip_special_tokens=True).strip()


class Runner:
    def __init__(self, adapter):
        import mech_lib as ML
        self.ML, self.ad = ML, adapter
        self.L = len(adapter.decoder_layers())
        self.st = ML.BlockState()
        self.tps, self.pre = {}, {}

    def tp(self, split, key):
        k = (split, *key)
        if k not in self.tps:
            fn = LW.heldout_prompt if split == "heldout" else LW.original_prompt
            self.tps[k] = self.ML.TextPrompt(self.ad, fn(*key))
        return self.tps[k]

    def positions(self, split, cell, key):
        tp = self.tp(split, key)
        if cell == "intact":
            return None
        if cell == "rand_win":
            return LW.rand_positions(tp.spans, len(tp.spans["H"]), *key)
        return list(tp.spans["H"])

    def build_prefixes(self, split, keys):
        t0 = time.perf_counter()
        with self.ML.eager_attention(self.ad):
            for key in keys:
                if (split, *key) not in self.pre:
                    self.pre[(split, *key)] = prefix_of(self.ad, self.tp(split, key).ids)
        return time.perf_counter() - t0

    def cell(self, split, cell, window, keys, reuse):
        """One cell over `keys`. Returns (rows, seconds)."""
        manager = self.ML.block_attention(self.ad, window, self.st) if window else self.ML.eager_attention(self.ad)
        rows = []
        t0 = time.perf_counter()
        with manager:
            for key in keys:
                tp, kp = self.tp(split, key), self.positions(split, cell, key)
                if reuse:
                    raw = resume(self.ad, tp.ids, self.st, kp, self.pre[(split, *key)])
                else:
                    raw = LW.gen_blocked(self.ad, tp.ids, self.st, kp)
                rows.append({"split": split, "cell": cell, "start": window[0] if window else -1, "end": window[1] if window else -1,
                             "lead": key[0], "N": key[1], "H": key[2], "key_pos": json.dumps(kp) if kp is not None else "", "raw": raw})
        return rows, time.perf_counter() - t0


def metrics(rows, base=None):
    sc = {(r["lead"], r["N"], r["H"]): LW.score(r["raw"], r["N"], r["H"]) for r in rows}
    out = {"role_errors": sum(s["rb"] for s in sc.values()), "minute_acc": sum(s["minute_ok"] for s in sc.values()) / len(sc)}
    if base is not None:
        b = {(r["lead"], r["N"], r["H"]): LW.score(r["raw"], r["N"], r["H"])["minute_ok"] for r in base}
        out["correct_to_wrong"] = sum(b[k] and not s["minute_ok"] for k, s in sc.items())
        out["wrong_to_correct"] = sum((not b[k]) and s["minute_ok"] for k, s in sc.items())
    return out


def gates(run, out, window):
    """LW1 G15 + smoke gate (forty-fifth entry item 9)."""
    keys = LW.keys()
    ok, info = LW.g15_gate(run.ad, lambda *k: run.tp("heldout", k), window, False)
    with run.ML.eager_attention(run.ad):
        sm = [LW.gen_blocked(run.ad, run.tp("heldout", k).ids, run.st, None) for k in keys[:: len(keys) // 5][:5]]
    n = sum(bool(LW.TIME_RE.search(str(r))) for r in sm)
    gate = {"G15": {"pass": bool(ok), **info}, "smoke": {"pass": n >= 3, "parsed": f"{n}/5", "replies": sm}}
    json.dump(gate, open(os.path.join(out, "gate.json"), "w"), indent=1)
    print("gates:", gate["G15"]["pass"], gate["smoke"]["parsed"], flush=True)
    if not (ok and n >= 3):
        raise SystemExit("GATE FAILED: no cells are run")


def pilot(run, out, keys):
    import pandas as pd
    window = LW.WINDOWS[run.ad.short_name]
    cells = {"intact": None, "H_all": (0, run.L), "H_win": window, "rand_win": window}
    gates(run, out, window)
    for k in keys:                                   # build prompts and warm up outside the timers
        run.tp("heldout", k)
    run.cell("heldout", "intact", None, keys[:5], False)
    rows, timing = [], {"n_keys": len(keys), "cells": {}}

    def save():
        pd.DataFrame(rows).to_csv(os.path.join(out, "pilot_replies.csv"), index=False)
        json.dump(timing, open(os.path.join(out, "pilot_timing.json"), "w"), indent=1)

    timing["prefix_seconds"] = run.build_prefixes("heldout", keys)
    pres = [run.pre[("heldout", *k)] for k in keys]
    timing["mean_prefix_tokens"] = sum(len(p[0]) for p in pres) / len(pres)
    timing["finished_in_prefix"] = sum(p[2] for p in pres)
    for mode, reuse in (("full", False), ("reuse", True)):
        for cell in PILOT_CELLS:
            r, sec = run.cell("heldout", cell, cells[cell], keys, reuse)
            rows += [{"mode": mode, **x} for x in r]
            timing["cells"].setdefault(mode, {})[cell] = sec
            save()
            print(f"  {mode} {cell}: {sec:.0f}s ({sec / len(keys):.3f} s/key)", flush=True)


def sweep(run, out, keys, reuse, start_min, start_max):
    import pandas as pd
    if reuse:
        run.build_prefixes("original", keys)
    gates(run, out, (0, 4))
    dpath, rpath = os.path.join(out, "sweep_discovery.csv"), os.path.join(out, "sweep_discovery_replies.csv")
    replies = pd.read_csv(rpath, keep_default_na=False).to_dict("records") if os.path.exists(rpath) else []
    done = {}
    for r in replies:
        done.setdefault((r["start"], r["end"]), []).append(r)
    table = []
    for k in KS:
        for s in starts_for(run.L, k, start_min, start_max):
            w = (s, s + k)
            if len(done.get(w, [])) != len(keys):        # resume: complete windows are not rerun
                done[w], sec = run.cell("original", "H_win", w, keys, reuse)
                replies = [r for rs in done.values() for r in rs]
                pd.DataFrame(replies).to_csv(rpath, index=False)
                print(f"  discovery k={k} start={s}: {sec:.0f}s", flush=True)
            m = metrics(done[w])
            table.append({"k": k, "start": s, "role_errors": m["role_errors"], "minute_acc": m["minute_acc"]})
            pd.DataFrame(table).to_csv(dpath, index=False)
    chosen = {k: min((t["role_errors"], t["start"]) for t in table if t["k"] == k)[1] for k in KS}
    if reuse:
        run.build_prefixes("heldout", keys)
    base, _ = run.cell("heldout", "intact", None, keys, reuse)
    held = [{"k": 0, "cell": "intact", "chosen_start": -1, **metrics(base, base)}]
    all_rows = [{"k": 0, **r} for r in base]
    for k in KS:
        w = (chosen[k], chosen[k] + k)
        for cell in ("H_win", "rand_win"):
            r, _ = run.cell("heldout", cell, w, keys, reuse)
            held.append({"k": k, "cell": cell, "chosen_start": chosen[k], **metrics(r, base)})
            all_rows += [{"k": k, **x} for x in r]
            pd.DataFrame(held).to_csv(os.path.join(out, "sweep_heldout.csv"), index=False)
            pd.DataFrame(all_rows).to_csv(os.path.join(out, "sweep_heldout_replies.csv"), index=False)
            print(f"  held-out k={k} {cell} {w}: done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pilot", "sweep"])
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out_dir", default=os.path.join("results", "window_sweep"))
    ap.add_argument("--reuse", choices=["yes", "no"])
    ap.add_argument("--start_min", type=int)
    ap.add_argument("--start_max", type=int)
    a = ap.parse_args()
    if a.stage == "sweep" and a.reuse is None:
        ap.error("--reuse yes|no is required for the sweep (decided by the pilot)")
    import torch
    import transformers
    from adapters import get_adapter, output_dir_for
    assert LW.check_prompts()
    transformers.set_seed(0)
    adapter = get_adapter(model_id=a.model_id, adapter_name=a.adapter)
    adapter.load(a.model_id)
    out = output_dir_for(a.out_dir, adapter)
    os.makedirs(out, exist_ok=True)
    run = Runner(adapter)
    dtype = str(next(adapter.model.parameters()).dtype)
    cfg = {"script": "window_sweep.py", "stage": a.stage, "model": adapter.short_name, "model_id": a.model_id, "dtype": dtype, "n_layers": run.L,
           "reuse": a.reuse, "start_min": a.start_min, "start_max": a.start_max, "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY")},
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    json.dump(cfg, open(os.path.join(out, f"{a.stage}_run_config.json"), "w"), indent=1)
    expected = "torch.float16" if adapter.short_name.startswith("qwen") else "torch.bfloat16"
    assert dtype == expected, f"dtype {dtype}, the LW1 run used {expected}"
    keys = LW.keys()
    if a.stage == "pilot":
        assert adapter.short_name == "qwen2.5-vl-3b", "the pilot is Qwen2.5-VL-3B only"
        pilot(run, out, keys)
    else:
        sweep(run, out, keys, a.reuse == "yes", a.start_min, a.start_max)
    print("done:", out, flush=True)


if __name__ == "__main__":
    main()
