"""Offline test (tiny random Gemma3 with a character-level tokenizer, CPU, no download) of the ROLE ISOLATION machinery (PREREG_MECHANISM.md nineteenth entry):
mech_lib.BlockState mirror fields, greedy_generate_role_blocked, mech_e3.part_d_roleiso / role_iso_gate.  It tests code, not science.
R1  the hour-slot (mirror) block removes the N keys from the rows [P-1, position of ':') in EVERY layer (local and global), leaves the minute-slot rows (':' and later) and every other key untouched
R2  the minute-slot block (H keys) acts on the rows [position of ':', end) exactly as before; 'both' = mirror + H block with disjoint row ranges, N visible to minute rows, H visible to hour rows
R3  with the mirror fields unset, the hook and greedy_generate_blocked behave exactly as before (same text, same mask edits); an empty mirror block equals no hook
R4  hook counters: m_calls / h_calls fire as specified (h only after a ':' was generated)
R5  part_d_roleiso (smoke) writes e3d_roleiso.csv with the six cells and the fired flags, the gate G14 file is written
usage: python tests/test_role_isolation_offline.py"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

import mech_e3 as E3  # noqa: E402
import mech_lib as ML  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

REAL_FORWARD = ML.forward_logits
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


def scripted(ad, text_tokens):
    """Wrap ML.forward_logits so the argmax of the LAST row follows a script (one token per generation step) while the real forward (hooks and all) still runs."""
    real = REAL_FORWARD
    tok = ad.processor.tokenizer
    seq = [tok.convert_tokens_to_ids(c) for c in text_tokens]
    state = {"step": 0, "last_masks": None}

    def fake(adapter, ids):
        out = real(adapter, ids)
        out = out.clone()
        k = min(state["step"], len(seq) - 1)
        out[:, -1, :] = -1e4
        out[:, -1, seq[k]] = 1e4
        state["step"] += 1
        return out
    return fake, state


def run_script(ad, tp, st, script, **kw):
    """Generate with the scripted model; capture the (post-block) additive mask seen by layer 0 / last layer in the LAST forward."""
    attn = ML.find_attention_modules(ad.decoder_layers())
    seen = {}
    fake, state = scripted(ad, script)
    ML.forward_logits = fake
    handles = []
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
                text, cnt = ML.greedy_generate_role_blocked(ad, tp.ids, st, **kw)
            finally:
                for h in handles:
                    h.remove()
    finally:
        ML.forward_logits = REAL_FORWARD
    return text, cnt, seen


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for tag, window in (("window 1024 (all layers see the whole prompt)", 1024), ("window 32 (local layers mask)", 32)):
            print(f"--- tiny Gemma, {tag}")
            model, proc = T.build_char_gemma(window=window)
            ctx = T.make_ctx(model, proc, os.path.join(tmp, str(window)))
            ad, L = ctx.adapter, ctx.L
            tp = ctx.prompt(0, 4, 9)
            P = tp.P
            Nk = torch.as_tensor(tp.spans["N"], dtype=torch.long)
            Hk = torch.as_tensor(tp.spans["H"], dtype=torch.long)
            nonNH = [j for j in range(P) if j not in set(Nk.tolist()) | set(Hk.tolist())]
            script = list("10:30")          # hour digits, ':' (generation index 2), minute digits -> the loop stops when HH:MM is complete
            c = P + 2                       # absolute position of the ':' token
            # unblocked reference mask of the final forward (T = P + 4)
            st0 = ML.BlockState()
            _, _, ref = run_script(ad, tp, st0, script)
            T_ = P + 4
            check("reference run saw a (P+4)x(P+4) mask", ref[0].shape == (T_, T_), str(tuple(ref[0].shape)))
            # ---- mirror only
            st = ML.BlockState()
            text, cnt, seen = run_script(ad, tp, st, script, m_key_pos=Nk)
            check("script generated 10:30", text == "10:30", repr(text))
            for li in (0, L - 1):
                blocked = ~seen[li][P - 1:c][:, Nk]
                check(f"R1 layer {li}: rows [P-1, ':') cannot see the N keys", bool(blocked.all()))
                check(f"R1 layer {li}: rows before P-1 and rows from ':' on are untouched (N keys visible as in the reference)",
                      bool((seen[li][:P - 1] == ref[li][:P - 1]).all()) and bool((seen[li][c:] == ref[li][c:]).all()))
                check(f"R1 layer {li}: all non-N keys untouched in every row", bool((seen[li][:, nonNH + Hk.tolist()] == ref[li][:, nonNH + Hk.tolist()]).all()))
            check("R4 mirror fired, minute part did not", cnt["m_calls"] > 0 and cnt["h_calls"] == 0, str(cnt))
            # ---- H only (the existing block) through the new function
            st = ML.BlockState()
            text, cnt, seen = run_script(ad, tp, st, script, h_key_pos=Hk)
            for li in (0, L - 1):
                check(f"R2 layer {li}: rows [':', end) cannot see the H keys; earlier rows untouched",
                      bool((~seen[li][c:][:, Hk]).all()) and bool((seen[li][:c] == ref[li][:c]).all()))
            check("R4 minute part fired, mirror did not", cnt["h_calls"] > 0 and cnt["m_calls"] == 0, str(cnt))
            # ---- both
            st = ML.BlockState()
            text, cnt, seen = run_script(ad, tp, st, script, h_key_pos=Hk, m_key_pos=Nk)
            for li in (0, L - 1):
                s_ = seen[li]
                check(f"R2 layer {li}: both: hour rows blind to N but see H; minute rows blind to H but see N",
                      bool((~s_[P - 1:c][:, Nk]).all()) and bool((~s_[c:][:, Hk]).all()) and bool((s_[c:][:, Nk] == ref[li][c:][:, Nk]).all()) and bool((s_[P - 1:c][:, Hk] == ref[li][P - 1:c][:, Hk]).all()))
            check("R4 both fired", cnt["m_calls"] > 0 and cnt["h_calls"] > 0, str(cnt))
            # ---- no colon ever generated: mirror applies to all generated rows, minute part never fires
            st = ML.BlockState()
            text, cnt, seen = run_script(ad, tp, st, list("abcd") * 3, h_key_pos=Hk, m_key_pos=Nk, max_new=4)
            check("no ':' generated: h part never fired, mirror fired", cnt["h_calls"] == 0 and cnt["m_calls"] > 0, str(cnt))
            check("no ':' generated: all answer rows [P-1, end) blind to N", bool((~seen[0][P - 1:][:, Nk]).all()))
            # ---- R3: fields unset == old behaviour
            a = ML.greedy_generate_blocked(ad, tp.ids, ML.BlockState(), key_pos=None, max_new=6)
            st = ML.BlockState()
            with ML.block_attention(ad, (0, L), st):
                b = ML.greedy_generate_blocked(ad, tp.ids, st, key_pos=[], max_new=6)
                c2 = ML.greedy_generate_blocked(ad, tp.ids, st, key_pos=tp.spans["H"], max_new=6)
            check("R3 empty block equals no hook (existing function)", a == b, f"{a!r} {b!r}")
            st = ML.BlockState()
            with ML.block_attention(ad, (0, L), st):
                d, _ = ML.greedy_generate_role_blocked(ad, tp.ids, st, h_key_pos=tp.spans["H"], max_new=6)
            check("R3 role function with only an H block == existing function with the same H block", c2 == d, f"{c2!r} {d!r}")
            st = ML.BlockState()
            with ML.block_attention(ad, (0, L), st):
                e, _ = ML.greedy_generate_role_blocked(ad, tp.ids, st, max_new=6)
            check("R3 role function with no block == no hook", e == a, f"{e!r} {a!r}")
            # ---- R5 part d role isolation on the tiny model (smoke)
            ctx.args.d_mode = "role_iso"
            raised = False
            try:
                E3.part_d(ctx)               # the REAL gate G14 on the random toy model: the toy is insensitive (like G7b before), so the gate must refuse
            except RuntimeError as err:
                raised = "G14" in str(err)
            gate = pd.read_csv(os.path.join(ctx.out, "roleiso_gate.csv")).iloc[0]
            print("      G14 on the random toy model:", dict(gate))
            check("R5 G14 machinery: empty-block difference ~ 0, hook fired on every layer, and the gate REFUSES to run cells when the block changes nothing",
                  gate.empty_block_max_diff_nats < 1e-3 and bool(gate.fired_every_layer) and raised and not os.path.exists(os.path.join(ctx.out, "e3d_roleiso.csv")))
            real_gate = E3.role_iso_gate
            E3.role_iso_gate = lambda c_, st_: None      # bypass the gate only to exercise the cell loop on the toy model
            try:
                E3.part_d(ctx)
            finally:
                E3.role_iso_gate = real_gate
            d_ = pd.read_csv(os.path.join(ctx.out, "e3d_roleiso.csv"))
            check("R5 six cells written", sorted(d_.cell.unique()) == sorted(E3.ROLE_ISO_CELLS), str(sorted(d_.cell.unique())))
            fl = d_.groupby("cell")[["m_fired", "h_fired"]].mean()
            check("R5 fired flags: mirror cells fire the mirror part in every generation, intact/H_all never", all(fl.loc[c_, "m_fired"] == 1.0 for c_ in ("mirror", "both", "random_mirror", "random_both"))
                  and fl.loc["intact", "m_fired"] == 0 and fl.loc["H_all", "m_fired"] == 0)
            check("R5 summarize_d is a no-op in role_iso mode", E3.summarize_d(ctx) is None)
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
