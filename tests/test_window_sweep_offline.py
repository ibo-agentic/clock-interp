"""Offline CODE check of window_sweep.py on a TINY RANDOM 10-layer Gemma3 with a character tokenizer (CPU, no download, everything in a temporary folder; the numbers mean nothing).
A wrapper restricts the model's next token to digits / ':' so that replies look like times while the digits still depend on the (blocked or unblocked) forward.
Runs: lw1.run (stand-in for the stored LW1 replies), window_sweep.py main() pilot, analysis/check_window_pilot.py, and the sweep with and without prefix reuse.
usage: python tests/test_window_sweep_offline.py"""
import collections
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

import adapters  # noqa: E402
import lw1 as LW  # noqa: E402
import mech_lib as ML  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402
import window_sweep as WS  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}", flush=True)


model, proc = T.build_char_gemma(window=1024, layer_types=("sliding_attention",) * 9 + ("full_attention",))
ad = T.make_ctx(model, proc, tempfile.mkdtemp()).adapter
ad.short_name = "qwen2.5-vl-3b"
ad.model = ad.model.to(torch.float16)
ad.load = lambda model_id=None: None
adapters.get_adapter = lambda model_id=None, adapter_name=None: ad
LW.WINDOWS["qwen2.5-vl-3b"] = (4, 8)

tok = proc.tokenizer
DIGITS = [tok.convert_tokens_to_ids(c) for c in "0123456789"]
COLON = tok.convert_tokens_to_ids(":")
EOS = tok.eos_token_id
real_forward = ML.forward_logits


def timelike(adapter, ids):
    lg = real_forward(adapter, ids).float() * 200.0          # a random tiny model is almost flat: scale so that a block moves its log-probs
    row = ids[0].tolist()
    n = 0
    while row[-1 - n] in DIGITS or row[-1 - n] == COLON:
        n += 1
    gen = row[len(row) - n:]
    kind = sum(row[:len(row) - n]) % 6          # fixed per prompt, so that every prefix path occurs
    if kind == 1:
        allowed = DIGITS                        # never a ':' -> the reply runs to max_new
    elif COLON in gen or n == 0:
        allowed = DIGITS + ([EOS] if n == 0 else [])
    elif n == 1:
        allowed = [COLON] if kind == 0 else DIGITS      # ':' after one digit, otherwise after two
    else:
        allowed = [COLON]
    mask = torch.full_like(lg[0, -1], -1e4)          # finite: lw1.g15_gate subtracts log-probs, -inf - -inf would be NaN
    mask[allowed] = 0
    lg[0, -1] += mask
    return lg


ML.forward_logits = timelike

with tempfile.TemporaryDirectory() as tmp:
    lw_dir = os.path.join(tmp, "results", "lw1")
    ws_dir = os.path.join(tmp, "results", "window_sweep")
    LW.run("tiny", None, lw_dir, smoke=False, adapter=ad)
    sys.argv = ["window_sweep.py", "--stage", "pilot", "--model_id", "tiny", "--adapter", "qwen2.5-vl-3b", "--out_dir", ws_dir]
    WS.main()
    p = pd.read_csv(os.path.join(ws_dir, "qwen2.5-vl-3b", "pilot_replies.csv"), keep_default_na=False, dtype=str)
    stored = pd.read_csv(os.path.join(lw_dir, "qwen2.5-vl-3b", "lw1_heldout.csv"), keep_default_na=False, dtype=str)
    idx = ["cell", "lead", "N", "H"]
    full, reu, st = (x.set_index(idx).sort_index() for x in (p[p["mode"] == "full"], p[p["mode"] == "reuse"], stored))
    check("pilot ran end to end: 1728 replies per mode", len(full) == len(reu) == len(st) == 1728)
    check("pilot: reuse identical to no-reuse", (full.raw == reu.raw).all(), f"{int((full.raw == reu.raw).sum())}/1728")
    check("pilot: both identical to lw1.run", (st.raw == reu.raw).all() and (st.raw == full.raw).all())
    for c in ("H_all", "H_win", "rand_win"):
        d = int((full.loc[c].raw != full.loc["intact"].raw).sum())
        check(f"the block changes replies in {c} (otherwise identity says nothing)", d > 0, f"{d}/432 differ from intact")
    run = WS.Runner(ad)
    run.build_prefixes("heldout", LW.keys())
    kinds = collections.Counter(("colon@%s" % c if c is not None else "no colon") + (" finished" if f else "") for _, c, f in run.pre.values())
    check("prefix paths exercised: more than one colon position and replies ending inside the prefix", len([k for k in kinds if k.startswith("colon")]) >= 2 and any("finished" in k for k in kinds), str(dict(kinds)))

    r = subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "check_window_pilot.py")], cwd=tmp, capture_output=True, text=True)
    check("check_window_pilot.py runs and allows reuse", r.returncode == 0 and "prefix reuse allowed (100% identical to stored): YES" in r.stdout and "stop rule" in r.stdout and "PILOT ONLY" in r.stdout, r.stderr[-600:])

    all_keys = LW.keys()
    LW.keys = lambda: all_keys[::9]             # 48 keys for the sweep part
    LW.check_prompts = lambda: True             # it asserts 432 keys; it already ran on all of them in the pilot above
    out = {}
    for mode in ("no", "yes"):
        d = os.path.join(tmp, "sweep_" + mode)
        sys.argv = ["window_sweep.py", "--stage", "sweep", "--model_id", "tiny", "--adapter", "qwen2.5-vl-3b", "--reuse", mode, "--out_dir", d]
        WS.main()
        out[mode] = {f: pd.read_csv(os.path.join(d, "qwen2.5-vl-3b", f + ".csv"), keep_default_na=False)
                     for f in ("sweep_discovery", "sweep_heldout", "sweep_discovery_replies", "sweep_heldout_replies")}
    n_win = sum(len(WS.starts_for(10, k)) for k in WS.KS)
    check("sweep ran end to end: one discovery row per window; baseline + 5 windows + 5 controls", len(out["yes"]["sweep_discovery"]) == n_win and len(out["yes"]["sweep_heldout"]) == 11, f"{n_win} windows")
    for f in out["no"]:
        check(f"sweep: {f} identical with and without reuse", out["no"][f].equals(out["yes"][f]), f"{len(out['no'][f])} rows")
    before = os.path.getmtime(os.path.join(tmp, "sweep_yes", "qwen2.5-vl-3b", "sweep_discovery_replies.csv"))
    WS.main()
    check("sweep resume: complete windows are not rerun", os.path.getmtime(os.path.join(tmp, "sweep_yes", "qwen2.5-vl-3b", "sweep_discovery_replies.csv")) == before)

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
