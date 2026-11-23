"""battery.py -- the "role-binding battery" (PREREG_MECHANISM.md twenty-fifth entry; exploratory): three two-number tasks (date, coordinates, scoreboard) written into two output slots.

Notation: u = the number of output slot 1, v = the number of output slot 2. "slot1_first" = the clause giving u is mentioned first (canonical); "slot2_first" = the clause giving v is mentioned first.
  date   : "The month is {u} and the day is {v}. Write the date as MM/DD."                          u=M 1..12, v=D 1..28  (336 keys)
  coords : "x is {u} and y is {v}. Write the point as (x, y)."                                      u=X, v=Y 1..18        (324 keys)
  score  : "The home team scored {u} and the away team scored {v}. Write the score as home-away using digits only."   u=H, v=A 0..17 (324 keys)
Conditions: text (no image; full keys; both orders), matching (matching image) and blank (white image) on the HALF keys (every other key in sorted (u,v) order), probe (matching image, prompt WITHOUT numbers,
60 evenly spaced half keys).  Decoding as the earlier runs: greedy, max_new_tokens 32, adapter.build_inputs(path_or_None, prompt) -> adapter.generate_answer (Qwen: CLOCK_REP_PENALTY=1.0, Gemma: CLOCK_DTYPE=bfloat16,
Gemma-12B: CLOCK_MAX_MEMORY; all set by the notebook).  Raw replies only are written; labels are computed by analysis/analyze_battery.py.  Images are drawn here (PIL, DejaVu fonts shipped with matplotlib), 512 x 512.

usage:
  python battery.py render --out_dir docs/battery_samples [--n 3]                      # BAT-0: sample images only (CPU)
  python battery.py run --model_id <hf id> --adapter <name> --parts text,image,probe [--tasks date,coords,score] [--out_dir results/battery] [--img_dir battery_images] [--smoke]"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

import order_generality as OG

TASKS = ["date", "coords", "score"]
ORDERS = ["slot1_first", "slot2_first"]
MAX_NEW = 32
IMG = 512

# (first clause, second clause) in the canonical order and (first, second) in the flipped order, plus the shared instruction tail
PROMPT_PARTS = {
    "date": {"slot1_first": ("The month is {u}", "the day is {v}"), "slot2_first": ("The day is {v}", "the month is {u}"), "tail": "Write the date as MM/DD."},
    "coords": {"slot1_first": ("x is {u}", "y is {v}"), "slot2_first": ("y is {v}", "x is {u}"), "tail": "Write the point as (x, y)."},
    "score": {"slot1_first": ("The home team scored {u}", "the away team scored {v}"), "slot2_first": ("The away team scored {v}", "the home team scored {u}"),
              "tail": "Write the score as home-away using digits only."},
}
PROBE_PROMPTS = {"date": "Read the date from the calendar page. Write it as MM/DD.", "coords": "Read the position of the dot on the grid. Write it as (x, y).",
                 "score": "Read the score on the scoreboard. Write the score as home-away using digits only."}
SLOT_NAMES = {"date": ("month", "day"), "coords": ("x", "y"), "score": ("home", "away")}
MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"]
DAYS_IN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


# ----------------------------------------------------------------------------------------------------------------------------------
# prompts and keys
# ----------------------------------------------------------------------------------------------------------------------------------
def prompt_for(task, order, u, v):
    p = PROMPT_PARTS[task]
    a, b = p[order]
    return f"{a} and {b}. {p['tail']}".format(u=u, v=v)


def keys(task):
    if task == "date":
        return [(m, d) for m in range(1, 13) for d in range(1, 29)]          # 336
    if task == "coords":
        return [(x, y) for x in range(1, 19) for y in range(1, 19)]          # 324
    if task == "score":
        return [(h, a) for h in range(0, 18) for a in range(0, 18)]          # 324
    raise ValueError(task)


def half_keys(task):
    return keys(task)[::2]                  # every other key in sorted (u, v) order: 168 (date), 162 (coords, score)


def probe_keys(task, n=60):
    hk = half_keys(task)
    idx = np.unique(np.round(np.linspace(0, len(hk) - 1, n)).astype(int))
    return [hk[i] for i in idx]


def check_prompts():
    """S1 (twenty-fifth entry): for every key of every task the slot2_first prompt is the slot1_first prompt with the two clauses exchanged (same instruction tail, same numbers); the date prompts are
    those of order_generality.py (twenty-third entry)."""
    for task in TASKS:
        for u, v in keys(task):
            c, f = prompt_for(task, "slot1_first", u, v), prompt_for(task, "slot2_first", u, v)
            cs, ts = c.split(". ", 1)[0], c.split(". ", 1)[1]
            fs, tf = f.split(". ", 1)[0], f.split(". ", 1)[1]
            assert ts == tf, (task, c, f)
            c1, c2 = cs.split(" and ", 1)
            f1, f2 = fs.split(" and ", 1)
            low = lambda s: s[0].lower() + s[1:]
            assert low(f1) == low(c2) and low(f2) == low(c1), f"clauses not exchanged: {c!r} vs {f!r}"
            assert sorted(re.findall(r"\d+", c)) == sorted(re.findall(r"\d+", f)) and len(re.findall(r"\d+", c)) == 2
            if task == "date":
                assert c == OG.date_prompt("month_first", u, v) and f == OG.date_prompt("day_first", u, v), "date prompt differs from order_generality.py"
    return True


# ----------------------------------------------------------------------------------------------------------------------------------
# parsers and labels
# ----------------------------------------------------------------------------------------------------------------------------------
def parse(task, text):
    """(slot1, slot2) ints, or None. Markdown is normalised first (textnorm)."""
    from textnorm import normalize_reply
    t = normalize_reply(str(text))
    if task == "date":
        m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", t)
    elif task == "coords":
        m = re.search(r"\(\s*(\d{1,2})\s*,\s*(\d{1,2})\s*\)", t)
        if not m:
            ints = re.findall(r"\d+", t)
            return (int(ints[0]), int(ints[1])) if len(ints) >= 2 else None
    elif task == "score":
        m = re.search(r"(\d{1,2})\s*[-–—]\s*(\d{1,2})", t)
    else:
        raise ValueError(task)
    return (int(m.group(1)), int(m.group(2))) if m else None


def label(u, v, parsed):
    """correct / swap / leak_12 / leak_21 / other / unparsed.  swap = (v, u); leak_12 = (u, u) (number 1 copied into slot 2); leak_21 = (v, v) (number 2 copied into slot 1).
    Keys with u == v are labelled correct when the answer is right and are excluded from swap and leak counts by the analysis."""
    if parsed is None:
        return "unparsed"
    a, b = parsed
    if a == u and b == v:
        return "correct"
    if u != v and a == v and b == u:
        return "swap"
    if u != v and a == u and b == u:
        return "leak_12"
    if u != v and a == v and b == v:
        return "leak_21"
    return "other"


# ----------------------------------------------------------------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------------------------------------------------------------
def _fonts(size, bold=False):
    import matplotlib
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), size)


def _center_text(dr, xy, text, font, fill):
    l, t, r, b = dr.textbbox((0, 0), text, font=font)
    dr.text((xy[0] - (l + r) / 2, xy[1] - (t + b) / 2), text, font=font, fill=fill)


def render_image(task, u, v, path):
    """Draw the matching image of one key; returns the manifest row (values and positions, no pixels)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (IMG, IMG), "white")
    dr = ImageDraw.Draw(img)
    man = {"task": task, "u": u, "v": v}
    if task == "date":                                     # calendar page: month name header, Mon-Sun columns, day numbers 1..N, day v circled in red
        M, D = u, v
        dr.rectangle([0, 0, IMG, 72], fill=(30, 60, 120))
        _center_text(dr, (IMG / 2, 36), MONTHS[M - 1], _fonts(40, True), "white")
        for c, lab in enumerate(["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]):
            _center_text(dr, (32 + c * 64 + 32, 98), lab, _fonts(20, True), (90, 90, 90))
        for n in range(1, DAYS_IN[M - 1] + 1):
            c, r = (n - 1) % 7, (n - 1) // 7
            cx, cy = 32 + c * 64 + 32, 120 + r * 64 + 32
            dr.rectangle([32 + c * 64, 120 + r * 64, 32 + (c + 1) * 64, 120 + (r + 1) * 64], outline=(200, 200, 200))
            _center_text(dr, (cx, cy), str(n), _fonts(26), "black")
            if n == D:
                dr.ellipse([cx - 27, cy - 27, cx + 27, cy + 27], outline=(220, 0, 0), width=4)
                man.update({"month_name": MONTHS[M - 1], "circle_center": [cx, cy]})
    elif task == "coords":                                  # 18 x 18 grid, ticks 1..18 on both axes, axis titles x and y, one red dot
        step, x0, y0 = 24, 72, 440
        px = lambda X: x0 + (X - 1) * step
        py = lambda Y: y0 - (Y - 1) * step
        for k in range(1, 19):
            dr.line([px(k), py(1), px(k), py(18)], fill=(215, 215, 215), width=1)
            dr.line([px(1), py(k), px(18), py(k)], fill=(215, 215, 215), width=1)
            _center_text(dr, (px(k), py(1) + 16), str(k), _fonts(12), "black")
            _center_text(dr, (px(1) - 20, py(k)), str(k), _fonts(12), "black")
        dr.line([px(1), py(1), px(18), py(1)], fill="black", width=2)
        dr.line([px(1), py(1), px(1), py(18)], fill="black", width=2)
        _center_text(dr, ((px(1) + px(18)) / 2, py(1) + 44), "x", _fonts(26, True), "black")
        _center_text(dr, (px(1) - 52, py(18) - 14), "y", _fonts(26, True), "black")
        cx, cy = px(u), py(v)
        dr.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(220, 0, 0))
        man.update({"dot_center": [cx, cy]})
    elif task == "score":                                   # dark panel, FINAL header, boxes HOME and AWAY with the two scores
        dr.rectangle([0, 0, IMG, IMG], fill=(15, 25, 60))
        _center_text(dr, (IMG / 2, 52), "FINAL", _fonts(46, True), "white")
        for (bx0, bx1, name, val) in ((40, 236, "HOME", u), (276, 472, "AWAY", v)):
            dr.rectangle([bx0, 110, bx1, 440], fill=(240, 240, 240))
            _center_text(dr, ((bx0 + bx1) / 2, 150), name, _fonts(34, True), (30, 30, 30))
            _center_text(dr, ((bx0 + bx1) / 2, 300), str(val), _fonts(150 if val < 10 else 118, True), (20, 20, 20))
        _center_text(dr, (IMG / 2, 290), "-", _fonts(60, True), "white")
        man.update({"home": u, "away": v})
    else:
        raise ValueError(task)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img.save(path)
    return man


def ensure_blank(img_dir):
    from PIL import Image
    p = os.path.join(img_dir, "blank.png")
    if not os.path.exists(p):
        os.makedirs(img_dir, exist_ok=True)
        Image.new("RGB", (IMG, IMG), "white").save(p)
    return p


def render_all(img_dir, tasks=TASKS):
    """Render the matching images of every half key; returns (manifest list, sha256 of the manifest = value/position hash, pixel hash of all files (logged only))."""
    man = []
    ph = hashlib.sha256()
    for task in tasks:
        for u, v in half_keys(task):
            p = os.path.join(img_dir, task, f"{task}_{u}_{v}.png")
            row = render_image(task, u, v, p)
            row["file"] = f"{task}/{task}_{u}_{v}.png"
            man.append(row)
            ph.update(open(p, "rb").read())
    ensure_blank(img_dir)
    mh = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man, mh, ph.hexdigest()


def image_path(img_dir, task, u, v):
    return os.path.join(img_dir, task, f"{task}_{u}_{v}.png")


# ----------------------------------------------------------------------------------------------------------------------------------
# generation
# ----------------------------------------------------------------------------------------------------------------------------------
def _gen(adapter, path, prompt, max_new):
    return adapter.generate_answer(adapter.build_inputs(path, prompt), max_new_tokens=max_new)


def smoke_gate(adapter, task, img_dir, with_images, max_new):
    """S5: 5 half keys x 2 orders x text / matching / blank (text only if with_images is False); passes if at least half of the replies of EVERY condition parse. Returns (ok, details)."""
    ks = half_keys(task)
    ks = [ks[i] for i in np.unique(np.round(np.linspace(0, len(ks) - 1, 5)).astype(int))]
    conds = ["text"] + (["matching", "blank"] if with_images else [])
    ok, det = True, {}
    for cond in conds:
        n_ok, n = 0, 0
        for u, v in ks:
            for order in ORDERS:
                path = None if cond == "text" else (image_path(img_dir, task, u, v) if cond == "matching" else os.path.join(img_dir, "blank.png"))
                raw = _gen(adapter, path, prompt_for(task, order, u, v), max_new)
                n_ok += int(parse(task, raw) is not None)
                n += 1
                if n <= 2:
                    print(f"   smoke [{task}/{cond}/{order}] u={u} v={v}: {raw!r}", flush=True)
        det[cond] = f"{n_ok}/{n}"
        ok &= n_ok >= 0.5 * n
    print(f"SMOKE GATE {task}: {det} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, det


def run(model_id, adapter_name, parts, tasks, out_dir, img_dir, max_new, smoke):
    import pandas as pd
    from tqdm import tqdm
    from transformers import set_seed
    from adapters import get_adapter, output_dir_for
    set_seed(0)
    assert check_prompts()
    with_images = any(p in parts for p in ("image", "probe"))
    man, mh, ph = ([], None, None)
    if with_images:
        man, mh, ph = render_all(img_dir, tasks)
        print(f"rendered {len(man)} matching images; manifest sha256 {mh[:16]} (pixel sha256 {ph[:16]}, logged only)", flush=True)
    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    out_base = output_dir_for(out_dir, adapter)
    os.makedirs(out_base, exist_ok=True)
    t0 = time.time()
    cfg = {"script": "battery.py", "model": adapter.short_name, "model_id": model_id or adapter.default_model_id, "parts": parts, "tasks_requested": tasks, "max_new_tokens": max_new,
           "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "smoke": smoke,
           "env": {k: os.environ.get(k) for k in ("CLOCK_DTYPE", "CLOCK_REP_PENALTY", "CLOCK_MAX_MEMORY")}, "prompts_check_S1": "passed (all keys, all tasks)",
           "manifest_sha256": mh, "pixel_sha256_logged_only": ph, "n_images": len(man), "n_keys": {t: [len(keys(t)), len(half_keys(t)), len(probe_keys(t))] for t in TASKS},
           "smoke_gate": {}, "tasks_skipped": []}
    passing = []
    for task in tasks:
        ok, det = smoke_gate(adapter, task, img_dir, with_images and "image" in parts, max_new)
        cfg["smoke_gate"][task] = {"pass": ok, "parse": det}
        (passing if ok else cfg["tasks_skipped"]).append(task)
    suffix = "_smoke" if smoke else ""
    rows = {"text": [], "image": [], "probe": []}

    def save(part):
        name = {"text": "battery_text", "image": "battery_image", "probe": "battery_probe"}[part]
        pd.DataFrame(rows[part]).to_csv(os.path.join(out_base, f"{name}{suffix}.csv"), index=False)

    def pick(ks):
        return ks[:: max(1, len(ks) // 5)][:5] if smoke else ks

    for task in passing:
        if "text" in parts:
            for u, v in tqdm(pick(keys(task)), desc=f"text {task} [{adapter.short_name}]"):
                for order in ORDERS:
                    prompt = prompt_for(task, order, u, v)
                    rows["text"].append({"model": adapter.short_name, "task": task, "condition": "text", "order": order, "u": u, "v": v, "prompt": prompt, "image": "",
                                         "raw_output": _gen(adapter, None, prompt, max_new)})
            save("text")
        if "image" in parts:
            for u, v in tqdm(pick(half_keys(task)), desc=f"image {task} [{adapter.short_name}]"):
                for cond in ("matching", "blank"):
                    path = image_path(img_dir, task, u, v) if cond == "matching" else os.path.join(img_dir, "blank.png")
                    for order in ORDERS:
                        prompt = prompt_for(task, order, u, v)
                        rows["image"].append({"model": adapter.short_name, "task": task, "condition": cond, "order": order, "u": u, "v": v, "prompt": prompt, "image": os.path.relpath(path, img_dir),
                                              "raw_output": _gen(adapter, path, prompt, max_new)})
            save("image")
        if "probe" in parts:
            for u, v in tqdm(pick(probe_keys(task)), desc=f"probe {task} [{adapter.short_name}]"):
                prompt = PROBE_PROMPTS[task]
                path = image_path(img_dir, task, u, v)
                rows["probe"].append({"model": adapter.short_name, "task": task, "condition": "probe", "order": "none", "u": u, "v": v, "prompt": prompt, "image": os.path.relpath(path, img_dir),
                                      "raw_output": _gen(adapter, path, prompt, max_new)})
            save("probe")
        print(f"task {task} done  elapsed {time.time() - t0:.0f}s", flush=True)
    cfg["seconds"] = round(time.time() - t0, 1)
    cfg["n_rows"] = {k: len(r) for k, r in rows.items()}
    json.dump(cfg, open(os.path.join(out_base, f"battery_run_config{suffix}.json"), "w"), indent=1)
    if not passing:
        sys.exit("SMOKE GATE FAILED for every task")


def render_samples(out_dir, n=3):
    os.makedirs(out_dir, exist_ok=True)
    picks = {"date": [(3, 17), (11, 5), (8, 28)], "coords": [(7, 12), (16, 3), (2, 18)], "score": [(7, 3), (0, 12), (17, 9)]}
    for task in TASKS:
        for u, v in picks[task][:n]:
            render_image(task, u, v, os.path.join(out_dir, f"sample_{task}_{u}_{v}.png"))
    print("wrote", sorted(os.listdir(out_dir)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "run"])
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--parts", default="text,image,probe")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--img_dir", default="battery_images")
    ap.add_argument("--max_new_tokens", type=int, default=MAX_NEW)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "render":
        render_samples(a.out_dir or os.path.join("docs", "battery_samples"), a.n)
    else:
        run(a.model_id, a.adapter, [p.strip() for p in a.parts.split(",")], [t.strip() for t in a.tasks.split(",")], a.out_dir or os.path.join("results", "battery"), a.img_dir,
            a.max_new_tokens, a.smoke)
