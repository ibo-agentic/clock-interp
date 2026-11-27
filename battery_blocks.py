"""battery_blocks.py -- causal blocks for the role-binding battery (PREREG_MECHANISM.md twenty-fifth entry, item 6; exploratory). Small models only, text only, canonical order (slot-1-first), the half keys.
Cells per task: intact; block2 (slot-2 answer rows cannot attend to the u-number tokens: the analogue of H_all); mirror (slot-1 answer rows cannot attend to the v-number tokens); both; random_mirror; random_both
(size-matched random spans from the instruction tokens).  Row definitions as in the nineteenth entry: slot-1 rows = the last prompt position and every generated token before the slot boundary
(rows [P-1, boundary position)); slot-2 rows = the boundary token and everything after it.  Boundary token = the first '/' (date), ',' (coordinates) or '-' (score) generated after at least one digit.
Everything additive: mech_lib.py / mech_e3.py are used, not changed (BlockState mirror fields, block_attention, eager_attention, forward_logits, guard_block).

usage: python battery_blocks.py --model_id <hf id> --adapter <name> --tasks date,coords,score [--out_dir results/battery] [--smoke]"""
import argparse
import datetime
import json
import os
import re
import sys
import time

import numpy as np
import torch

import battery as B
import mech_lib as ML

CELLS = ["intact", "block2", "mirror", "both", "random_mirror", "random_both"]
BOUNDARY_RE = {"date": r"\d[^\d]*?(/)", "coords": r"\d[^\d]*?(,)", "score": r"\d[^\d]*?([-–—])"}
STOP_RE = {"date": r"\d{1,2}/\d{2}", "coords": r"\(\s*\d{1,2}\s*,\s*\d{1,2}\s*\)", "score": r"\d{1,2}\s*[-–—]\s*\d{1,2}\D"}
# 2026-11-28 (twenty-ninth deviations entry, part 3): additive entries for the final-round tasks; the battery entries above are unchanged
BOUNDARY_RE.update({"money": r"\d[^\d]*?(\.)", "eggs": r"\d[^\d]*?([-–])"})
STOP_RE.update({"money": r"\d{1,3}\.\d{2}", "eggs": r"\d{1,2}\s*[-–]\s*\d{1,3}\D"})
ALL_TASKS = B.TASKS + ["money", "eggs"]          # seed index: the battery tasks keep their index 0-2


def task_api(task):
    """(half keys, prompt(u, v), order) of the prompt the blocks run on. Battery tasks: exactly the previous behaviour (half keys, the slot1_first prompt);
    final-round tasks: the RC cell of final_round.py (slot2_first)."""
    if task in B.TASKS:
        return B.half_keys(task), (lambda u, v: B.prompt_for(task, "slot1_first", u, v)), "slot1_first"
    import final_round as FR
    return FR.block_task(task)


class RolePrompt(ML.TextPrompt):
    """A text prompt with exactly two integers: spans["u"] / spans["v"] = the token indices of the u-number and the v-number (including the space token before the digits, as TextPrompt),
    spans["question"] = the instruction tokens (pool for the size-matched random spans), spans["last"]. `order` says which number is mentioned first."""

    def __init__(self, adapter, prompt, order):
        self.order = order
        super().__init__(adapter, prompt, find_spans=True)

    def _find_spans(self, adapter, prompt):
        proc = adapter.processor
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tok = proc.tokenizer
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc["input_ids"]) != self.ids[0].tolist():
            raise AssertionError("tokenizer(chat_text) differs from the adapter's input_ids -- cannot align spans")
        offs = enc["offset_mapping"]
        base = text.index(prompt)
        ms = list(re.finditer(r"\d+", prompt))
        if len(ms) != 2:
            raise AssertionError(f"expected exactly two integers in the prompt, found {len(ms)}: {prompt!r}")
        names = ("u", "v") if self.order == "slot1_first" else ("v", "u")
        out = {}
        for name, m in zip(names, ms):
            a, b = base + m.start() - 1, base + m.end()               # include the preceding space
            out[name] = [i for i, (s, e) in enumerate(offs) if e > a and s < b and e > s]
            dec = tok.decode([int(self.ids[0, i]) for i in out[name]]).strip()
            if dec != m.group():
                raise AssertionError(f"{name}-span decodes to {dec!r}, expected {m.group()!r}")
        q = prompt.find("Write the")
        out["question"] = ([i for i, (s, e) in enumerate(offs) if s >= base + q and e > s and i < self.P - 5] if q >= 0 else [])
        out["last"] = [self.P - 1]
        return out


def rand_positions(spans, n, seed):
    pool = spans["question"]
    if len(pool) < n:
        return None
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=n, replace=False).tolist())


@torch.no_grad()
def slot_generate(adapter, prompt_ids, state, task=None, block2_key=None, mirror_key=None, max_new=24, boundary_re=None, stop_re=None):
    """Greedy decode WITHOUT a KV cache with two independent blocks (see the module docstring); returns (text, {"m_calls", "h_calls"}, boundary_found).
    With boundary_re=r"(:)" and stop_re=the HH:MM pattern it reproduces mech_lib.greedy_generate_role_blocked (tested)."""
    tok = adapter.processor.tokenizer
    P = prompt_ids.shape[1]
    ids = prompt_ids.clone()
    gen = []
    eos = tok.eos_token_id
    state.q_start = None
    state.key_pos = None if block2_key is None else torch.as_tensor(block2_key, dtype=torch.long)
    state.m_key_pos = None if mirror_key is None else torch.as_tensor(mirror_key, dtype=torch.long)
    state.m_q_start = None if mirror_key is None else P - 1
    state.m_q_end = None
    state.calls = state.m_calls = state.h_calls = 0
    for kp in (block2_key, mirror_key):
        if kp is not None:
            ML.guard_block(kp, P)
    b_re = re.compile(boundary_re or BOUNDARY_RE[task])
    s_re = re.compile(stop_re or STOP_RE[task])
    found = False
    for _ in range(max_new):
        logits = ML.forward_logits(adapter, ids)[:, -1, :]
        nxt = int(logits.argmax(-1))
        if nxt == eos or nxt in getattr(tok, "all_special_ids", []):
            break
        gen.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
        text = tok.decode(gen, skip_special_tokens=True)
        if not found and b_re.search(text):
            found = True
            for i in range(len(gen)):
                if b_re.search(tok.decode(gen[:i + 1], skip_special_tokens=True)):
                    if block2_key is not None:
                        state.q_start = P + i
                    if mirror_key is not None:
                        state.m_q_end = P + i
                    break
        if s_re.search(text):
            break
    counts = {"m_calls": int(state.m_calls), "h_calls": int(state.h_calls)}
    state.q_start = state.key_pos = state.m_key_pos = state.m_q_start = state.m_q_end = None
    return tok.decode(gen, skip_special_tokens=True).strip(), counts, found


def block_gate(adapter, task, st, out_base, smoke=False):
    """G14-style gate per task (teacher-forced, 6 half keys): an EMPTY mirror block changes no next-token log-probability (< 1e-3 nats), a mirror block on the v-number tokens changes it for >= 50% of the keys,
    and the hook modifies the mask on every decoder layer. Returns True/False and writes battery_blocks_gate_<task>.csv."""
    import pandas as pd
    L = len(adapter.decoder_layers())
    ks, pfn, order = task_api(task)
    ks = [ks[i] for i in np.unique(np.round(np.linspace(0, len(ks) - 1, 3 if smoke else 6)).astype(int))]
    changed, empty_diff, fired = 0, 0.0, True
    for u, v in ks:
        rp = RolePrompt(adapter, pfn(u, v), order)
        with ML.eager_attention(adapter):
            base = torch.log_softmax(ML.forward_logits(adapter, rp.ids)[0, -1].float().cpu(), -1)
        st.q_start = st.key_pos = None
        st.m_key_pos, st.m_q_start, st.m_q_end, st.calls, st.m_calls = torch.zeros(0, dtype=torch.long), rp.P - 1, None, 0, 0
        with ML.block_attention(adapter, (0, L), st):
            e = torch.log_softmax(ML.forward_logits(adapter, rp.ids)[0, -1].float().cpu(), -1)
        empty_diff = max(empty_diff, float((e - base).abs().max()))
        st.m_key_pos, st.m_q_start, st.m_q_end, st.calls, st.m_calls = torch.as_tensor(rp.spans["v"], dtype=torch.long), rp.P - 1, None, 0, 0
        with ML.block_attention(adapter, (0, L), st):
            b = torch.log_softmax(ML.forward_logits(adapter, rp.ids)[0, -1].float().cpu(), -1)
        fired &= (st.m_calls == L)
        changed += int(float((b - base).abs().max()) > 0.01)
    st.m_key_pos = st.m_q_start = st.m_q_end = None
    ok = empty_diff < 1e-3 and changed >= 0.5 * len(ks) and fired
    print(f"  G14 [{task}]: empty-block max diff {empty_diff:.2e} (< 1e-3), mirror changed log-probs for {changed}/{len(ks)} keys (>= 50%), hook fired on every layer: {fired} -> {'PASS' if ok else 'FAIL'}", flush=True)
    pd.DataFrame([{"task": task, "empty_block_max_diff_nats": empty_diff, "mirror_changed": f"{changed}/{len(ks)}", "fired_every_layer": fired, "pass": ok}]).to_csv(
        os.path.join(out_base, f"battery_blocks_gate_{task}.csv"), index=False)
    return ok


def run_cells(adapter, task, st, max_new, smoke):
    """The six cells for one task; returns a list of row dicts."""
    L = len(adapter.decoder_layers())
    ti = ALL_TASKS.index(task)
    ks, pfn, order = task_api(task)
    if smoke:
        ks = ks[:: max(1, len(ks) // 4)][:4]
    prompts = {(u, v): RolePrompt(adapter, pfn(u, v), order) for u, v in ks}
    rows = []
    for cell in CELLS:
        manager = ML.eager_attention(adapter) if cell == "intact" else ML.block_attention(adapter, (0, L), st)
        t0 = time.time()
        with manager:
            for (u, v) in ks:
                rp = prompts[(u, v)]
                seed_u = hash((ti, u, v)) % (2 ** 31)
                seed_v = hash((ti, u, v, 7919)) % (2 ** 31)
                b2 = m = None
                if cell in ("block2", "both"):
                    b2 = rp.spans["u"]
                if cell in ("mirror", "both"):
                    m = rp.spans["v"]
                if cell in ("random_mirror", "random_both"):
                    m = rand_positions(rp.spans, len(rp.spans["v"]), seed_v)
                if cell == "random_both":
                    b2 = rand_positions(rp.spans, len(rp.spans["u"]), seed_u)
                if (cell in ("random_mirror", "random_both") and m is None) or (cell == "random_both" and b2 is None):
                    raise RuntimeError("random span could not be drawn (instruction span too short)")
                raw, cnt, found = slot_generate(adapter, rp.ids, st, task=task, block2_key=b2, mirror_key=m, max_new=max_new)
                rows.append({"model": adapter.short_name, "task": task, "cell": cell, "u": u, "v": v, "raw": raw, "m_fired": cnt["m_calls"] > 0, "h_fired": cnt["h_calls"] > 0, "has_boundary": bool(found)})
        print(f"  [{task}] cell {cell}: {len(ks)} keys, {time.time() - t0:.0f}s", flush=True)
    return rows


def run(model_id, adapter_name, tasks, out_dir, max_new, smoke):
    import pandas as pd
    from transformers import set_seed
    from adapters import get_adapter, output_dir_for
    set_seed(0)
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    st = ML.BlockState()
    t0 = time.time()
    cfg = {"script": "battery_blocks.py", "model": adapter.short_name, "model_id": model_id or adapter.default_model_id, "tasks_requested": tasks, "max_new_tokens": max_new, "smoke": smoke,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY", "CLOCK_MAX_MEMORY")},
           "gate": {}, "tasks_skipped": []}
    allrows = []
    for task in tasks:
        ok = block_gate(adapter, task, st, out_base, smoke)
        cfg["gate"][task] = bool(ok)
        if not ok:
            cfg["tasks_skipped"].append(task)
            continue
        allrows += run_cells(adapter, task, st, max_new, smoke)
        pd.DataFrame(allrows).to_csv(os.path.join(out_base, f"battery_blocks{'_smoke' if smoke else ''}.csv"), index=False)
    cfg["seconds"] = round(time.time() - t0, 1)
    json.dump(cfg, open(os.path.join(out_base, f"battery_blocks_run_config{'_smoke' if smoke else ''}.json"), "w"), indent=1)
    if not allrows:
        sys.exit("G14 gate FAILED for every task: no cells were run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks", default=",".join(B.TASKS), help="battery tasks (date, coords, score) and/or final-round tasks (money, eggs)")
    ap.add_argument("--out_dir", default=os.path.join("results", "battery"))
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model_id, a.adapter, [t.strip() for t in a.tasks.split(",")], a.out_dir, a.max_new_tokens, a.smoke)
