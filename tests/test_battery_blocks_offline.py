"""Offline test (tiny random Gemma3, character-level tokenizer, CPU) of battery_blocks.py: the span finder (RolePrompt), the boundary-aware block generation (slot_generate), the G14-style gate and the cell loop.
RB1 spans: the u- and v-number tokens decode to the right digits for every task, both orders, several keys (an assertion inside RolePrompt), and the instruction pool is large enough for the random controls
RB2 slot_generate reproduces mech_lib.greedy_generate_role_blocked (the clock) EXACTLY (text and hook counters) when given the clock boundary ':' and the HH:MM stop pattern: no block, H block, N block, both
RB3 masks: for the date ('/'), coordinates (',') and score ('-') boundaries, in every layer: slot-1 rows [P-1, boundary) cannot see the v keys, slot-2 rows [boundary, end) cannot see the u keys, nothing else changes
RB4 counters, no-boundary case; RB5 gate refuses the insensitive toy model; the cell loop (gate bypassed) writes six cells with the right fired flags.
usage: python tests/test_battery_blocks_offline.py"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import battery as B  # noqa: E402
import battery_blocks as BB  # noqa: E402
import mech_lib as ML  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

REAL_FORWARD = ML.forward_logits
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


def scripted(ad, chars):
    tok = ad.processor.tokenizer
    seq = [tok.convert_tokens_to_ids(c) for c in chars]
    state = {"step": 0}

    def fake(adapter, ids):
        out = REAL_FORWARD(adapter, ids).clone()
        k = min(state["step"], len(seq) - 1)
        out[:, -1, :] = -1e4
        out[:, -1, seq[k]] = 1e4
        state["step"] += 1
        return out
    return fake


def run_script(ad, st, chars, fn, *args, **kw):
    """Run fn(*args, **kw) with the scripted model; capture the (post-block) additive mask seen by the first and last attention layer in the LAST forward."""
    attn = ML.find_attention_modules(ad.decoder_layers())
    seen, handles = {}, []
    ML.forward_logits = scripted(ad, chars)
    try:
        with ML.block_attention(ad, (0, len(attn)), st):
            for i in (0, len(attn) - 1):
                def mk(i):
                    def h(_m, args, kwargs):
                        m, _ = ML._extract_mask(args, kwargs)
                        seen[i] = (m[0, 0] == 0).cpu()
                    return h
                handles.append(attn[i].register_forward_pre_hook(mk(i), with_kwargs=True))
            try:
                res = fn(*args, **kw)
            finally:
                for h in handles:
                    h.remove()
    finally:
        ML.forward_logits = REAL_FORWARD
    return res, seen


with tempfile.TemporaryDirectory() as tmp:
    for tag, window in (("window 1024", 1024), ("window 32 (local layers mask)", 32)):
        print(f"--- tiny Gemma, {tag}")
        model, proc = T.build_char_gemma(window=window)
        ctx = T.make_ctx(model, proc, os.path.join(tmp, str(window)))
        ad = ctx.adapter
        L = ctx.L
        # ---------------- RB1 spans
        n_pool = []
        for task in B.TASKS:
            for order in B.ORDERS:
                for (u, v) in ((3, 17), (11, 5), (0, 12))[: 3 if task == "score" else 2] if task != "coords" else ((7, 12), (16, 3)):
                    if task == "date" and v > 28:
                        continue
                    rp = BB.RolePrompt(ad, B.prompt_for(task, order, u, v), order)
                    n_pool.append(len(rp.spans["question"]))
                    assert len(rp.spans["u"]) >= 1 and len(rp.spans["v"]) >= 1
        check("RB1 spans decode to the right digits (all tasks, both orders) and the instruction pool is >= 8 tokens", min(n_pool) >= 8, f"min pool {min(n_pool)}")
        rp = BB.RolePrompt(ad, B.prompt_for("score", "slot2_first", 17, 9), "slot2_first")
        tk = ad.processor.tokenizer
        check("RB1 slot2_first: the FIRST number is v", tk.decode([int(rp.ids[0, i]) for i in rp.spans["v"]]).strip() == "9" and tk.decode([int(rp.ids[0, i]) for i in rp.spans["u"]]).strip() == "17")
        # ---------------- RB2 equivalence with the clock role-blocked generation
        ctx.args.d_mode = "role_iso"
        tp = ctx.prompt(0, 4, 9)
        clock_pat = ML.TIME_RE.pattern
        for kind, (h_key, m_key) in {"none": (None, None), "H": (tp.spans["H"], None), "N": (None, tp.spans["N"]), "both": (tp.spans["H"], tp.spans["N"])}.items():
            st1, st2 = ML.BlockState(), ML.BlockState()
            (a, ca), _ = run_script(ad, st1, list("10:30"), lambda: ML.greedy_generate_role_blocked(ad, tp.ids, st1, h_key_pos=h_key, m_key_pos=m_key, max_new=8))
            (b, cb, _f), _ = run_script(ad, st2, list("10:30"), lambda: BB.slot_generate(ad, tp.ids, st2, task=None, block2_key=h_key, mirror_key=m_key, max_new=8, boundary_re=r"(:)", stop_re=clock_pat))
            check(f"RB2 clock equivalence [{kind}]: same text and same hook counters", a == b == "10:30" and ca == cb, f"{a!r} {b!r} {ca} {cb}")
        # ---------------- RB3 masks per boundary
        scripts = {"date": ("03/17", (3, 17), None), "coords": ("(7, 12)", (7, 12), None), "score": ("7-3 ", (7, 3), None)}
        for task, (chars, (u, v), _) in scripts.items():
            rp = BB.RolePrompt(ad, B.prompt_for(task, "slot1_first", u, v), "slot1_first")
            P = rp.P
            U = torch.as_tensor(rp.spans["u"], dtype=torch.long)
            V = torch.as_tensor(rp.spans["v"], dtype=torch.long)
            other = [j for j in range(P) if j not in set(U.tolist()) | set(V.tolist())]
            st0 = ML.BlockState()
            (t0, _, f0), ref = run_script(ad, st0, list(chars), lambda: BB.slot_generate(ad, rp.ids, st0, task=task, max_new=10))
            T_ = ref[0].shape[0]
            bidx = {"date": 2, "coords": 2, "score": 1}[task]            # index of the boundary token in the generated text
            c = P + bidx
            check(f"RB3 [{task}] scripted answer generated and the boundary was found", t0.replace(" ", "") == chars.replace(" ", "") and f0, f"{t0!r}")
            st = ML.BlockState()
            (t1, cnt1, f1), seen = run_script(ad, st, list(chars), lambda: BB.slot_generate(ad, rp.ids, st, task=task, block2_key=U, mirror_key=V, max_new=10))
            for li in (0, L - 1):
                s_ = seen[li]
                good = (bool((~s_[P - 1:c][:, V]).all()) and bool((~s_[c:][:, U]).all()) and bool((s_[c:][:, V] == ref[li][c:][:, V]).all())
                        and bool((s_[P - 1:c][:, U] == ref[li][P - 1:c][:, U]).all()) and bool((s_[:P - 1] == ref[li][:P - 1]).all()))
                check(f"RB3 [{task}] layer {li}: slot-1 rows [P-1, boundary) blind to v, slot-2 rows [boundary, end) blind to u, u visible to slot 1, v visible to slot 2, earlier rows untouched", good)
                check(f"RB3 [{task}] layer {li}: every other key untouched", bool((s_[:, other] == ref[li][:, other]).all()))
            check(f"RB4 [{task}] both counters fired", cnt1["m_calls"] > 0 and cnt1["h_calls"] > 0 and f1, str(cnt1))
            st = ML.BlockState()
            (t2, cnt2, f2), _ = run_script(ad, st, list("abcd") * 3, lambda: BB.slot_generate(ad, rp.ids, st, task=task, block2_key=U, mirror_key=V, max_new=4))
            check(f"RB4 [{task}] no boundary generated: slot-2 part never fires, mirror fires, found=False", cnt2["h_calls"] == 0 and cnt2["m_calls"] > 0 and not f2, str(cnt2))
        # ---------------- RB5 gate and cell loop on the toy model
        st = ML.BlockState()
        out_base = os.path.join(tmp, f"g{window}")
        os.makedirs(out_base, exist_ok=True)
        gate_ok = BB.block_gate(ad, "date", st, out_base, smoke=True)
        g = pd.read_csv(os.path.join(out_base, "battery_blocks_gate_date.csv")).iloc[0]
        ch, nn = (int(x) for x in str(g.mirror_changed).split("/"))
        check("RB5 gate: empty-block diff ~ 0, hook fired on every layer, and the verdict equals 'mirror changed >= 50% of the keys' (the random toy is insensitive at window 1024, so it is refused there)",
              g.empty_block_max_diff_nats < 1e-3 and bool(g.fired_every_layer) and gate_ok == (ch >= 0.5 * nn), f"changed {ch}/{nn}, gate_ok={gate_ok}")
        rows = BB.run_cells(ad, "coords", ML.BlockState(), 4, smoke=True)
        d = pd.DataFrame(rows)
        check("RB5 six cells x 4 smoke keys", sorted(d.cell.unique()) == sorted(BB.CELLS) and len(d) == 24)
        fl = d.groupby("cell")[["m_fired", "h_fired"]].mean()
        check("RB5 fired flags: mirror cells always fire the mirror part, intact never; no boundary on the toy so the slot-2 part never fires",
              all(fl.loc[c_, "m_fired"] == 1.0 for c_ in ("mirror", "both", "random_mirror", "random_both")) and fl.loc["intact", "m_fired"] == 0 and (fl.h_fired == 0).all())
        sizes = {"u": len(BB.RolePrompt(ad, B.prompt_for("coords", "slot1_first", 7, 12), "slot1_first").spans["u"]), "v": len(BB.RolePrompt(ad, B.prompt_for("coords", "slot1_first", 7, 12), "slot1_first").spans["v"])}
        rp = BB.RolePrompt(ad, B.prompt_for("coords", "slot1_first", 7, 12), "slot1_first")
        rm = BB.rand_positions(rp.spans, sizes["v"], 5)
        check("RB5 random spans are size matched and inside the instruction pool", len(rm) == sizes["v"] and set(rm) <= set(rp.spans["question"]))
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
