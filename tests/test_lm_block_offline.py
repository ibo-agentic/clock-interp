"""Offline test of lm_block_test.py (fifty-sixth entry) on a TINY RANDOM 36-layer Qwen2 with a character tokenizer. CPU, no download. It tests code, not science.
usage: python tests/test_lm_block_offline.py"""
import contextlib
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

import final_round as FR  # noqa: E402
import lm_block_test as S  # noqa: E402
import lw1 as LW  # noqa: E402
import mech_e3 as E3  # noqa: E402
import run_base_llm as BL  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


_, proc = T.build_char_gemma(window=1024)
tok = proc.tokenizer
tok.chat_template = "{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>assistant\n{% endif %}"
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=36, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048)
model = Qwen2ForCausalLM(cfg).eval()
ads = {m: S.LMAdapter(model, tok, m) for m in S.MODELS}

check("two models, Instruct primary", S.MODELS == ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B"] and S.ROLES["qwen2.5-3b-instruct"] == "primary")
check("window = the Qwen2.5-VL-3B window of LW1, layers 24-27; 24 new tokens; 36 layers", S.WINDOW == (24, 28) and S.MAX_NEW == 24 and S.N_LAYERS == 36)
check("432 keys, cell A prompts of run_base_llm", len(S.keys()) == 432 and all(S.prompt_of(*k) == FR.clock_prompt("A", *k) for k in S.keys()))
for mid, ad in ads.items():
    p = S.prompt_of(1, 7, 10)
    ids = ad.build_inputs(None, p)["input_ids"][0].tolist()
    want = tok(BL.build_text(tok, mid, p), add_special_tokens=False)["input_ids"]
    tp = S.ML.TextPrompt(ad, p)
    check(f"{BL.short_name(mid)}: input ids are those of run_base_llm; spans found; N/H decode to the digits", ids == want and tok.decode([ids[i] for i in tp.spans["H"]]).strip() == "10" and tok.decode([ids[i] for i in tp.spans["N"]]).strip() == "7", str(len(ids)))
    for cell in S.CELLS[1:]:
        kp = S.key_positions(cell, tp.spans, 1, 7, 10)
        if cell.startswith("rand"):
            good = len(kp) == len(tp.spans["H"]) and set(kp) <= set(tp.spans["question"]) and not set(kp) & set(tp.spans["H"] + tp.spans["N"])
        else:
            good = kp == tp.spans["N" if cell == "N_all" else "H"]
        check(f"{BL.short_name(mid)}: positions of {cell}", good, str(kp))
    check(f"{BL.short_name(mid)}: rand_all is the E3d draw, rand_win the LW1 draw",
          S.key_positions("rand_all", tp.spans, 1, 7, 10) == E3.rand_positions(tp.spans, len(tp.spans["H"]), hash((1, 7, 10)) % (2 ** 31))
          and S.key_positions("rand_win", tp.spans, 1, 7, 10) == LW.rand_positions(tp.spans, len(tp.spans["H"]), 1, 7, 10))
check("layers per cell", [S.layers_of(c, 36) for c in S.CELLS] == [None, (0, 36), (0, 36), (24, 28), (24, 28), (0, 36)])
gok, info = S.block_gate(ads[S.MODELS[0]], S.keys()[:2])
check("block gate on the tiny model: empty block no-op, hook on all 36 layers", gok and info["hook_calls_per_forward"] == [36] and info["empty_block_max_diff_nats"] < 1e-3, str(info))

with tempfile.TemporaryDirectory() as tmp:
    sub = S.keys()[:3]
    stored = os.path.join(tmp, "stored.csv")
    pd.DataFrame([{"model": "qwen2.5-3b", "cell": "A", "lead_in_id": l, "position": n, "hour": h, "raw_output": "The clock shows 01:01."} for l, n, h in S.keys()]).to_csv(stored, index=False)
    rows = [{"lead": l, "N": n, "H": h, "raw": "01:01"} for l, n, h in S.keys()]
    check("replication gate: same first HH:MM counts although the text differs", S.replication_gate(rows, stored, "qwen2.5-3b")[0])
    for r in rows[:21]:
        r["raw"] = "02:02"
    check("replication gate: 411 of 432 (95.1%) passes", S.replication_gate(rows, stored, "qwen2.5-3b") == (True, {"matched": 411, "of": 432, "need": ">= 95%"}))
    rows[21]["raw"] = "02:02"
    check("replication gate: 410 of 432 fails", not S.replication_gate(rows, stored, "qwen2.5-3b")[0])
    stopped = False
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            S.run(S.MODELS[1], os.path.join(tmp, "out"), stored, adapter=ads[S.MODELS[1]], key_list=sub)
    except SystemExit as e:
        stopped = "REPLICATION GATE FAILED" in str(e)
    d = pd.read_csv(os.path.join(tmp, "out", "qwen2.5-3b", "lm_block.csv"), keep_default_na=False)
    check("run: stops after intact when the replication gate fails (3 keys cannot reach 432)", stopped and set(d.cell) == {"intact"})
    orig = S.replication_gate
    S.replication_gate = lambda rows, path, short: (True, {"matched": len(rows), "of": len(rows), "need": "test"})
    with contextlib.redirect_stdout(io.StringIO()):
        S.run(S.MODELS[1], os.path.join(tmp, "out"), stored, adapter=ads[S.MODELS[1]], key_list=sub)
    S.replication_gate = orig
    d = pd.read_csv(os.path.join(tmp, "out", "qwen2.5-3b", "lm_block.csv"), keep_default_na=False)
    check("run: all six cells written with the layer bounds", list(dict.fromkeys(d.cell)) == S.CELLS and len(d) == 18 and set(d[d.cell == "H_win"].start) == {24} and set(d[d.cell == "H_win"].end) == {28})


# ---- rules on synthetic cells
def frame(fn):
    d = pd.DataFrame([{"lead": l, "N": n, "H": h, "raw": fn(l, n, h)} for l, n, h in S.keys()])
    return S.label(d).set_index(["lead", "N", "H"]).sort_index()


leak = lambda l, n, h: f"{h:02d}:{(h % 12) * 5:02d}"
good = lambda l, n, h: f"{h:02d}:{(n % 12) * 5:02d}"
mix = lambda share: (lambda l, n, h: good(l, n, h) if (n * 5 + h + l) % 10 < share else leak(l, n, h))
w = {"intact": frame(mix(4)), "H_all": frame(mix(9)), "rand_all": frame(mix(4)), "H_win": frame(mix(8)), "rand_win": frame(mix(4)), "N_all": frame(mix(1))}
a_ok, i = S.rule_all(w)
check("all-layer rule supported on a clear synthetic effect", a_ok and i["leak_rel_drop"] > 0.3 and i["acc_ci_points"][0] > 0, str(i["leak_rel_drop"]))
check("all-layer rule fails when the random control moves >= 2 points", not S.rule_all({**w, "rand_all": frame(mix(6))})[0])
check("all-layer rule fails without an effect", not S.rule_all({**w, "H_all": w["intact"]})[0])
check("window rule supported", S.rule_window(w)[0] == "supported")
check("window rule: removing less than half of the all-layer effect fails", S.rule_window({**w, "H_win": frame(mix(5))})[0] == "not supported")
check("window rule: random control moving > 2 points fails", S.rule_window({**w, "rand_win": frame(mix(5))})[0] == "not supported")
check("window rule: not evaluable when the all-layer block removes < 10 role errors", S.rule_window({**w, "H_all": w["intact"]})[0] == "not evaluable")
with tempfile.TemporaryDirectory() as tmp:
    base = os.path.join(tmp, "qwen2.5-3b-instruct")
    os.makedirs(base)
    pd.concat([w[c].reset_index()[["lead", "N", "H", "raw"]].assign(cell=c) for c in S.CELLS]).to_csv(os.path.join(base, "lm_block.csv"), index=False)
    json.dump({"gate_block": {"pass": True, "empty_block_max_diff_nats": 0.0, "hook_calls_per_forward": [36]}, "gate_replication": {"pass": True, "matched": 432, "of": 432}},
              open(os.path.join(base, "lm_block_run_config.json"), "w"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.analyze(tmp)
    rep = buf.getvalue()
    check("analysis: both rules, reverse block, missing model reported; files written", "ALL LAYERS (E3d rule)" in rep and "-> SUPPORTED" in rep and "REVERSE (N) block" in rep
          and "NOT EVALUABLE" in rep and os.path.exists(os.path.join(tmp, "so4_report.txt")) and os.path.exists(os.path.join(tmp, "so4_summary.csv")), rep[-300:])

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
