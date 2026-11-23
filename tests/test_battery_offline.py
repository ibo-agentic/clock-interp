"""Offline test of battery.py (prompts, keys, parsers, labels, images, the run loop on a tiny random Gemma with the smoke gate bypassed / enforced).  CPU, no download.  Tests code, not science.
usage: python tests/test_battery_offline.py"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import battery as B  # noqa: E402
import order_generality as OG  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


# ------------------------------------------------------------------ prompts and keys
check("S1 prompt assertion (all keys, all tasks; date prompts == order_generality.py)", B.check_prompts())
check("full key counts 336 / 324 / 324", [len(B.keys(t)) for t in B.TASKS] == [336, 324, 324])
check("half key counts 168 / 162 / 162 (every other key), probe 60 each", [len(B.half_keys(t)) for t in B.TASKS] == [168, 162, 162] and [len(B.probe_keys(t)) for t in B.TASKS] == [60, 60, 60])
check("probe keys are a subset of the half keys and unique", all(set(B.probe_keys(t)) <= set(B.half_keys(t)) and len(set(B.probe_keys(t))) == 60 for t in B.TASKS))
check("ranges", min(k[0] for k in B.keys("score")) == 0 and max(k[1] for k in B.keys("date")) == 28 and max(k[0] for k in B.keys("coords")) == 18 and max(k[0] for k in B.keys("date")) == 12)
check("exact prompt texts", B.prompt_for("coords", "slot2_first", 7, 12) == "y is 12 and x is 7. Write the point as (x, y)."
      and B.prompt_for("score", "slot1_first", 7, 3) == "The home team scored 7 and the away team scored 3. Write the score as home-away using digits only."
      and B.prompt_for("score", "slot2_first", 7, 3) == "The away team scored 3 and the home team scored 7. Write the score as home-away using digits only."
      and B.prompt_for("date", "slot1_first", 3, 17) == "The month is 3 and the day is 17. Write the date as MM/DD.")
check("probe prompts contain no digits", all(not any(c.isdigit() for c in p) for p in B.PROBE_PROMPTS.values()))

# ------------------------------------------------------------------ parsers and labels
cases = [("date", "03/17", (3, 17)), ("date", "**03/17**", (3, 17)), ("date", "The date is 17/03.", (17, 3)), ("date", "no idea", None),
         ("coords", "(7, 12)", (7, 12)), ("coords", "7, 12", (7, 12)), ("coords", "x=7, y=12", (7, 12)), ("coords", "(x, y) = (7, 12)", (7, 12)), ("coords", "**(12, 7)**", (12, 7)), ("coords", "hello", None),
         ("score", "7-3", (7, 3)), ("score", "7 – 3", (7, 3)), ("score", "home-away: 7-3", (7, 3)), ("score", "17-9", (17, 9)), ("score", "seven", None)]
bad = [(t, s, B.parse(t, s), e) for t, s, e in cases if B.parse(t, s) != e]
check("parsers", not bad, str(bad))
lab = [B.label(3, 17, (3, 17)), B.label(3, 17, (17, 3)), B.label(3, 17, (3, 3)), B.label(3, 17, (17, 17)), B.label(3, 17, (3, 16)), B.label(3, 17, None), B.label(5, 5, (5, 5)), B.label(5, 5, (5, 4))]
check("labels (correct, swap, leak_12, leak_21, other, unparsed, tie correct, tie other)", lab == ["correct", "swap", "leak_12", "leak_21", "other", "unparsed", "correct", "other"], str(lab))

# ------------------------------------------------------------------ images
with tempfile.TemporaryDirectory() as tmp:
    d1, d2 = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    man1, h1, p1 = B.render_all(d1)
    man2, h2, p2 = B.render_all(d2)
    check("render_all: 168 + 162 + 162 = 492 matching images + blank", len(man1) == 492 and os.path.exists(os.path.join(d1, "blank.png")))
    check("manifest hash identical across two renders (and pixel hash on this machine)", h1 == h2 and p1 == p2)
    sizes = {Image.open(os.path.join(d1, m["file"])).size for m in man1}
    check("every image is 512 x 512", sizes == {(512, 512)})
    stds = [np.asarray(Image.open(os.path.join(d1, m["file"])).convert("L")).std() for m in man1[::25]]
    check("images are not blank", min(stds) > 5, f"min std {min(stds):.1f}")
    a, b = (np.asarray(Image.open(os.path.join(d1, f"date/date_{u}_{v}.png"))) for (u, v) in ((3, 17), (3, 19)))
    check("different keys give different images", (a != b).any())
    check("blank image is white", (np.asarray(Image.open(os.path.join(d1, "blank.png"))) == 255).all())
    check("manifest carries values and positions", all(("circle_center" in m) for m in man1 if m["task"] == "date") and all(("dot_center" in m) for m in man1 if m["task"] == "coords")
          and all(("home" in m) for m in man1 if m["task"] == "score"))

    # ------------------------------------------------------------------ run loop on a tiny random Gemma
    import adapters  # noqa: E402
    import test_gemma_e3d_offline as T  # noqa: E402
    model, proc = T.build_char_gemma(window=1024)
    ctx = T.make_ctx(model, proc, os.path.join(tmp, "x"))
    ad = ctx.adapter
    ad.load = lambda model_id=None: None
    ad.default_model_id = "tiny"
    adapters.get_adapter = lambda **kw: ad
    img_dir = os.path.join(tmp, "imgs")
    # (1) the smoke gate refuses a toy model whose replies do not parse: every task is skipped -> SystemExit
    B.render_all(img_dir)
    gate_refused = False
    try:
        B.run("tiny", "gemma-3-4b-it", ["text", "image", "probe"], B.TASKS, os.path.join(tmp, "o1"), img_dir, 4, smoke=True)
    except SystemExit as e:
        gate_refused = "SMOKE GATE FAILED" in str(e)
    check("smoke gate refuses a toy model whose replies do not parse (all tasks skipped)", gate_refused)
    # (2) bypass the gate to exercise the generation loops
    real = B.smoke_gate
    B.smoke_gate = lambda adapter, task, img_dir, with_images, max_new: (True, {})
    try:
        B.run("tiny", "gemma-3-4b-it", ["text", "image", "probe"], ["date", "score"], os.path.join(tmp, "o2"), img_dir, 4, smoke=True)
    finally:
        B.smoke_gate = real
    d = os.path.join(tmp, "o2", ad.short_name)
    t = pd.read_csv(os.path.join(d, "battery_text_smoke.csv"))
    im = pd.read_csv(os.path.join(d, "battery_image_smoke.csv"))
    pr = pd.read_csv(os.path.join(d, "battery_probe_smoke.csv"))
    check("smoke rows: text 5 keys x 2 orders x 2 tasks, image x2 conditions, probe 5 keys x 2 tasks", len(t) == 20 and len(im) == 40 and len(pr) == 10, f"{len(t)} {len(im)} {len(pr)}")
    check("conditions and orders", set(im.condition) == {"matching", "blank"} and set(t.order) == {"slot1_first", "slot2_first"} and set(pr.order) == {"none"})
    check("matching images reference the key's own file, blank the blank file", all(r.image.endswith(f"{r.task}_{r.u}_{r.v}.png") for r in im[im.condition == "matching"].itertuples())
          and (im[im.condition == "blank"].image == "blank.png").all())
    check("probe prompt has no numbers", not pr.prompt.str.contains(r"\d").any())
    cfg = __import__("json").load(open(os.path.join(d, "battery_run_config_smoke.json")))
    check("run config records S1, manifest hash, key counts", cfg["prompts_check_S1"].startswith("passed") and len(cfg["manifest_sha256"]) == 64 and cfg["n_keys"]["date"] == [336, 168, 60])
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
