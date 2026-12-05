"""check_window_pilot.py (CPU only): the window-sweep pilot -- identical-replies match rate, seconds per key with / without prefix reuse, the forty-sixth entry's
Gemma rule, the stop rule and saving definition (forty-seventh entry) and projected hours. Standard library only.   usage (repo root): python analysis/check_window_pilot.py"""
import csv
import json
import os
import sys

PILOT = os.path.join("results", "window_sweep", "qwen2.5-vl-3b")
STORED = os.path.join("results", "lw1", "qwen2.5-vl-3b", "lw1_heldout.csv")
CELLS = ["intact", "H_all", "H_win", "rand_win"]
# seconds per 432-key pass in the LW1 logs (discovery-split pass, held-out pass); Qwen is replaced by the pilot measurement
LW1_PASS = {"internvl3-2b": (198, 198), "gemma-3-4b-it": (822, 479)}
WINDOWS_ALL = {"qwen2.5-vl-3b": 84, "internvl3-2b": 64, "gemma-3-4b-it": 79}
GEMMA_RESTRICTED = 39       # starts 14..28
HELD_PASSES = 11            # baseline + 5 chosen windows + 5 random-words controls


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = read(os.path.join(PILOT, "pilot_replies.csv"))
    timing = json.load(open(os.path.join(PILOT, "pilot_timing.json")))
    cfg = json.load(open(os.path.join(PILOT, "pilot_run_config.json")))
    gate = json.load(open(os.path.join(PILOT, "gate.json")))
    key = lambda r: (r["cell"], r["lead"], r["N"], r["H"])
    stored = {key(r): r for r in read(STORED)}
    new = {m: {key(r): r for r in rows if r["mode"] == m} for m in ("full", "reuse")}
    print(f"dtype {cfg['dtype']}; versions {cfg['versions']}; GPUs {cfg['gpus']}")
    print(f"gates: G15 {'PASS' if gate['G15']['pass'] else 'FAIL'}, smoke {gate['smoke']['parsed']}")
    print(f"stored LW1 replies: {len(stored)}; pilot replies: full {len(new['full'])}, reuse {len(new['reuse'])}\n")

    print("identical replies (string match)      reuse vs stored   no-reuse vs stored   reuse vs no-reuse")
    tot = [0, 0, 0]
    positions_ok = True
    for c in CELLS:
        ks = [k for k in stored if k[0] == c]
        n = [sum(k in new["reuse"] and new["reuse"][k]["raw"] == stored[k]["raw"] for k in ks),
             sum(k in new["full"] and new["full"][k]["raw"] == stored[k]["raw"] for k in ks),
             sum(k in new["full"] and k in new["reuse"] and new["full"][k]["raw"] == new["reuse"][k]["raw"] for k in ks)]
        positions_ok &= all(k in new[m] and new[m][k]["key_pos"] == stored[k]["key_pos"] for m in new for k in ks)
        tot = [a + b for a, b in zip(tot, n)]
        print(f"  {c:<34}{n[0]:>6}/{len(ks):<10}{n[1]:>6}/{len(ks):<13}{n[2]:>6}/{len(ks)}")
    N = len(stored)
    print(f"  {'ALL':<34}{tot[0]:>6}/{N:<10}{tot[1]:>6}/{N:<13}{tot[2]:>6}/{N}")
    print(f"  match rate                        {100 * tot[0] / N:>10.2f}%     {100 * tot[1] / N:>10.2f}%        {100 * tot[2] / N:>10.2f}%")
    print(f"  blocked positions identical to LW1: {positions_ok}")
    bad = [k for k in stored if k in new["reuse"] and new["reuse"][k]["raw"] != stored[k]["raw"]][:5]
    for k in bad:
        print(f"    mismatch {k}: stored {stored[k]['raw']!r} reuse {new['reuse'][k]['raw']!r}")
    allowed = N == 1728 and tot[0] == N and positions_ok and gate["G15"]["pass"] and gate["smoke"]["pass"]
    print(f"\nprefix reuse allowed (100% identical to stored): {'YES' if allowed else 'NO'}")

    n = timing["n_keys"]
    full, reu, pre = timing["cells"]["full"], timing["cells"]["reuse"], timing["prefix_seconds"]
    print(f"\nseconds per key ({n} keys per cell)   without reuse   with reuse (prefix not counted)")
    for c in CELLS:
        print(f"  {c:<34}{full[c] / n:>10.3f}      {reu[c] / n:>10.3f}")
    f_mean = sum(full[c] for c in CELLS) / 4
    r_mean = sum(reu[c] for c in CELLS) / 4
    print(f"  {'mean':<34}{f_mean / n:>10.3f}      {r_mean / n:>10.3f}")
    print(f"  prefix, built once per key: {pre / n:.3f} s/key (mean {timing['mean_prefix_tokens']:.2f} tokens; {timing['finished_in_prefix']} replies end inside it)")
    with_pre = r_mean + pre / 4
    print(f"  PILOT ONLY (prefix spread over the 4 pilot cells; decides nothing): {with_pre / n:.3f} s/key, saving {100 * (1 - with_pre / f_mean):.1f}%")

    ratio = r_mean / f_mean if allowed else 1.0
    passes = {"qwen2.5-vl-3b": (f_mean, f_mean), **LW1_PASS}

    def hours(model, windows, reuse=allowed):
        disc, held = passes[model]
        prefix = (pre * (disc + held) / f_mean) if reuse else 0.0       # one prefix build per key (discovery and held-out), scaled by the model's pass time
        return ((windows * disc + HELD_PASSES * held) * (ratio if reuse else 1.0) + prefix) / 3600

    # forty-seventh entry item 2: saving = projected Qwen FULL sweep with reuse (prefix once per key, spread over all windows) against without
    q = "qwen2.5-vl-3b"
    saving = 1 - hours(q, WINDOWS_ALL[q]) / hours(q, WINDOWS_ALL[q], False) if allowed else 0.0
    print(f"\nsaving, projected FULL sweep (used for the decision; 0 if reuse is not allowed): {100 * saving:.1f}%")

    total_all = sum(hours(m, w) for m, w in WINDOWS_ALL.items())
    restrict = saving < 0.40 or total_all > 8
    print("\nprojected session-hours (model loading not included; InternVL and Gemma are scaled from LW1 timings with the Qwen ratio: an assumption)")
    for m, w in WINDOWS_ALL.items():
        print(f"  {m:<16} all stride-2 starts ({w} windows): {hours(m, w):5.1f} h")
    print(f"  total, Gemma all starts: {total_all:.1f} h")
    print(f"  Gemma restricted to starts 14-28 ({GEMMA_RESTRICTED} windows): {hours('gemma-3-4b-it', GEMMA_RESTRICTED):.1f} h")
    total_r = total_all - hours("gemma-3-4b-it", 79) + hours("gemma-3-4b-it", GEMMA_RESTRICTED)
    print(f"  total, Gemma restricted: {total_r:.1f} h")
    print(f"\nGemma rule (saving < 40% or total with all starts > 8 h): {'RESTRICT Gemma to starts 14-28' if restrict else 'Gemma runs all starts'}")
    final = total_r if restrict else total_all
    print(f"stop rule (total under the Gemma rule = {final:.1f} h; limit 20 h): {'DROP THE SWEEP' if final > 20 else 'the sweep may go ahead (owner OK still needed)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
