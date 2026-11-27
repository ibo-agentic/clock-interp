"""
describe_check.py -- The key experiment.

The model often NAMES the right hand positions out loud, then computes the
wrong time. This measures, over many images, how often:
  (a) the described minute-hand number is correct
  (b) the described hour-hand number is correct
  (c) the final answer is correct
  (d) the description is right BUT the final answer is wrong  <- the finding
"""
import argparse, os, re
import pandas as pd
from tqdm import tqdm
from textnorm import normalize_reply   # markdown stripped before parsing, all models

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"   # this project's original model -- see adapters.py for others
PROMPT = ("Look at the clock. Which number is the long minute hand pointing at? "
          "Then which number is the short hour hand pointing at? "
          "Finally give the time as HH:MM.")
# 2026-11-28 (twenty-ninth deviations entry, part 4): the exact mirror of PROMPT with only the two hands swapped; used only with --prompt_order hour_first (default unchanged)
PROMPT_HOUR_FIRST = ("Look at the clock. Which number is the short hour hand pointing at? "
                     "Then which number is the long minute hand pointing at? "
                     "Finally give the time as HH:MM.")

MIN_RE  = re.compile(r"minute hand is pointing at (?:the )?(?:number )?(\d{1,2})", re.I)
HOUR_RE = re.compile(r"hour hand is pointing at (?:the )?(?:number )?(\d{1,2})", re.I)
TIME_RE = re.compile(r"(\d{1,2}):(\d{2})")
# TOLERANT hour-hand parse (robustness check only; the original HOUR_RE columns stay the primary result).
# Also matches wordings like "The short hour hand is pointing just past 12" / "... at the number 5" /
# "hour hand points to 3": the first number after "hour hand", skipping up to 40 non-digit characters that
# contain no sentence break, anchored on a preposition.  Original-regex matches are always reproduced.
HOUR_RE_TOL = re.compile(
    r"hour hand[^.\d]{0,40}?(?:at|to|on|near|around|toward|towards|past|after|before|between)\s+"
    r"(?:the\s+)?(?:number\s+)?(\d{1,2})", re.I)

# TOLERANT minute-hand parse, same construction as HOUR_RE_TOL: handles layouts such as "Minute hand: The long hand is pointing at the
# number 10" (label, colon, then a sentence whose subject is "the long hand"). Original MIN_RE matches are always reproduced.
MIN_RE_TOL = re.compile(
    r"minute hand[^.\d]{0,40}?(?:at|to|on|near|around|toward|towards|past|after|before|between)\s+"
    r"(?:the\s+)?(?:number\s+)?(\d{1,2})", re.I)

def parse_minute_tolerant(text):
    """Minute-hand number: original MIN_RE first (identical behaviour), else the tolerant pattern, else None."""
    text = normalize_reply(text if isinstance(text, str) else "")
    m = MIN_RE.search(text) or MIN_RE_TOL.search(text)
    return int(m.group(1)) if m else None

def parse_hour_tolerant(text):
    """Hour-hand number: original HOUR_RE first (identical behaviour), else the tolerant pattern, else None."""
    text = normalize_reply(text if isinstance(text, str) else "")
    m = HOUR_RE.search(text) or HOUR_RE_TOL.search(text)
    return int(m.group(1)) if m else None

def add_tolerant_columns(df):
    """Add said_hour_number_tolerant and hour_desc_ok_tolerant from the saved raw_answer text. The original
    columns are not modified. (Used by main(), by --recompute_tolerant and by compare_families.py.)"""
    df = df.copy()
    df["said_hour_number_tolerant"] = df["raw_answer"].map(parse_hour_tolerant)
    df["hour_desc_ok_tolerant"] = [bool(pd.notna(s) and int(s) == int(t))
                                   for s, t in zip(df["said_hour_number_tolerant"], df["true_hour_number"])]
    df["said_hour_number_tolerant"] = df["said_hour_number_tolerant"].astype("Int64")
    # tolerant MINUTE parse (added 2026-11-09, for Gemma's "Minute hand: The long hand is pointing at ..." layout); same +/-1 rule as minute_desc_ok
    df["said_minute_number_tolerant"] = df["raw_answer"].map(parse_minute_tolerant)
    df["minute_desc_ok_tolerant"] = [bool(pd.notna(s) and min((int(s) - int(t)) % 12, (int(t) - int(s)) % 12) <= 1)
                                     for s, t in zip(df["said_minute_number_tolerant"], df["true_minute_number"])]
    df["said_minute_number_tolerant"] = df["said_minute_number_tolerant"].astype("Int64")
    return df

def true_minute_number(minute):
    """Which clock number the minute hand is nearest (0-59 min -> 1-12)."""
    n = round(minute / 5) % 12
    return 12 if n == 0 else n

def true_hour_number(hour):
    return hour % 12 if hour % 12 != 0 else 12

def parse_reply(text):
    text = normalize_reply(text)
    m = MIN_RE.search(text); h = HOUR_RE.search(text); t = TIME_RE.search(text)
    return (int(m.group(1)) if m else None,
            int(h.group(1)) if h else None,
            (int(t.group(1)), int(t.group(2))) if t else None)

# ask(): used to be hardcoded Qwen chat-template + generate + trim -- now
# just adapter.build_inputs/generate_answer (see adapters.py's module
# docstring for why: this script asks a model something, and every script
# that does that shares one interface now instead of three near-duplicates).

def main(data_csv="data/data.csv", images_dir="data",
         out_csv=None, model_id=None, adapter_name=None, max_images=None, seed=0, prompt_order="minute_first", subset_n=None):
    from transformers import set_seed
    from adapters import get_adapter, output_dir_for
    set_seed(seed)
    df = pd.read_csv(data_csv)
    if max_images: df = df.head(max_images)
    if subset_n:      # additive: n evenly spaced rows (reproducibility re-run of the twenty-ninth entry); default None = all rows, unchanged
        import numpy as np
        df = df.iloc[np.unique(np.round(np.linspace(0, len(df) - 1, subset_n)).astype(int))].reset_index(drop=True)
    if prompt_order not in ("minute_first", "hour_first"):
        raise ValueError(prompt_order)
    prompt = PROMPT if prompt_order == "minute_first" else PROMPT_HOUR_FIRST

    adapter = get_adapter(model_id=model_id, adapter_name=adapter_name)
    adapter.load(model_id)
    if out_csv is None:
        out_csv = os.path.join(output_dir_for("results", adapter), "describe.csv" if prompt_order == "minute_first" else "describe_hourfirst.csv")

    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Describing clocks"):
        inputs = adapter.build_inputs(os.path.join(images_dir, r["filename"]), prompt)
        reply = adapter.generate_answer(inputs, max_new_tokens=120)
        said_min_num, said_hour_num, said_time = parse_reply(reply)
        tmn, thn = true_minute_number(r["minute"]), true_hour_number(r["hour"])
        rows.append({
            "filename": r["filename"], "true_hour": r["hour"], "true_minute": r["minute"],
            "true_minute_number": tmn, "true_hour_number": thn,
            "said_minute_number": said_min_num, "said_hour_number": said_hour_num,
            "pred_hour": said_time[0] if said_time else None,
            "pred_minute": said_time[1] if said_time else None,
            "raw_answer": reply,
            # allow +/-1 on the minute-hand number: the hand often sits between numbers
            "minute_desc_ok": (said_min_num is not None
                               and min((said_min_num - tmn) % 12, (tmn - said_min_num) % 12) <= 1),
            "hour_desc_ok": (said_hour_num is not None and said_hour_num == thn),
            "answer_ok": (said_time is not None
                          and said_time[0] % 12 == r["hour"] % 12 and said_time[1] == r["minute"]),
        })

    res = add_tolerant_columns(pd.DataFrame(rows))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    res.to_csv(out_csv, index=False)

    n = len(res)
    both_desc_ok = res["minute_desc_ok"] & res["hour_desc_ok"]
    print("\n=== DESCRIPTION vs ANSWER ===")
    print(f"  n images:                              {n}")
    print(f"  minute-hand number described right:    {res['minute_desc_ok'].mean():.1%}")
    print(f"  hour-hand number described right:      {res['hour_desc_ok'].mean():.1%}")
    print(f"  both described right:                  {both_desc_ok.mean():.1%}")
    print(f"  final answer right:                    {res['answer_ok'].mean():.1%}")
    if both_desc_ok.sum():
        print(f"  >> described BOTH right but answered WRONG: "
              f"{(both_desc_ok & ~res['answer_ok']).sum()}/{both_desc_ok.sum()} "
              f"({(~res.loc[both_desc_ok,'answer_ok']).mean():.1%} of those)")
    print(f"  parse failures (no numbers found):     {res['said_minute_number'].isna().mean():.1%}")
    print(f"\nSaved to {out_csv}")
    return res

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument("--out_csv", type=str, default=None,
                    help="default: results/<model_short_name>/describe.csv")
    p.add_argument("--data_csv", type=str, default="data/data.csv")
    p.add_argument("--images_dir", type=str, default="data")
    p.add_argument("--model_id", type=str, default=None)
    p.add_argument("--adapter", type=str, default=None)
    p.add_argument("--recompute_tolerant", nargs="+", default=None, metavar="DESCRIBE_CSV",
                   help="CPU only: add said_hour_number_tolerant / hour_desc_ok_tolerant and said_minute_number_tolerant / minute_desc_ok_tolerant to existing describe CSVs "
                        "in place, from their saved raw_answer (no model run); original columns are verified unchanged")
    p.add_argument("--prompt_order", choices=["minute_first", "hour_first"], default="minute_first",
                   help="hour_first = PROMPT_HOUR_FIRST (the hands asked in the order hour, minute); default unchanged")
    p.add_argument("--subset_n", type=int, default=None, help="only n evenly spaced rows of --data_csv (default: all)")
    a = p.parse_args()
    if a.recompute_tolerant:
        for path in a.recompute_tolerant:
            old = pd.read_csv(path)
            old = old[[c for c in old.columns if c not in ("said_hour_number_tolerant", "hour_desc_ok_tolerant", "said_minute_number_tolerant", "minute_desc_ok_tolerant")]]
            new = add_tolerant_columns(old)
            assert new[list(old.columns)].equals(old), "original columns changed -- refusing to write"
            new.to_csv(path, index=False)
            ch = new["said_hour_number"].isna() & new["said_hour_number_tolerant"].notna()
            print(f"{path}: original hour parse missed {int(new['said_hour_number'].isna().sum())}, tolerant parse recovers {int(ch.sum())}; "
                  f"hour_desc_ok {old['hour_desc_ok'].mean():.1%} -> tolerant {new['hour_desc_ok_tolerant'].mean():.1%}")
            cm = new["said_minute_number"].isna() & new["said_minute_number_tolerant"].notna()
            print(f"{' ' * len(path)}  original minute parse missed {int(new['said_minute_number'].isna().sum())}, tolerant parse recovers {int(cm.sum())}; "
                  f"minute_desc_ok {old['minute_desc_ok'].mean():.1%} -> tolerant {new['minute_desc_ok_tolerant'].mean():.1%}")
        raise SystemExit(0)
    main(data_csv=a.data_csv, images_dir=a.images_dir, model_id=a.model_id, adapter_name=a.adapter,
         max_images=a.max_images, out_csv=a.out_csv, prompt_order=a.prompt_order, subset_n=a.subset_n)
