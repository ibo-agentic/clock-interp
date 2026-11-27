"""No-clobber merge of the order-and-generality (OG) and battery (BAT-1..BAT-4) zips, unzipped to match_<name>_results/ (each Kaggle download wrapped the result zip, which was unzipped in place).
Never overwrites; existing targets are skipped and logged.  usage: python analysis/merge_OG_BAT.py -> results/_OG_BAT_merge_log.json"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = {"OG": "results/order_generality", "BAT1": "results/battery", "BAT2": "results/battery", "BAT3": "results/battery", "BAT4": "results/battery"}
log = {"copied": [], "skipped_existing": []}
for name, dest in JOBS.items():
    src = os.path.join(ROOT, f"match_{name}_results")
    pairs = [(os.path.join(src, "STATUS.txt"), os.path.join(ROOT, dest, f"{name}_STATUS.txt")), (os.path.join(src, "status.json"), os.path.join(ROOT, dest, f"{name}_status.json")),
             (os.path.join(src, "env.txt"), os.path.join(ROOT, dest, f"{name}_env.txt"))]
    for sub, d in (("results", "results"), ("logs", os.path.join(dest, f"{name}_logs"))):
        for dp, _, fs in os.walk(os.path.join(src, sub)):
            for f in fs:
                rel = os.path.relpath(os.path.join(dp, f), os.path.join(src, sub))
                pairs.append((os.path.join(dp, f), os.path.join(ROOT, d, rel)))
    for s, d in pairs:
        if not os.path.exists(s):
            continue
        if os.path.exists(d):
            log["skipped_existing"].append(os.path.relpath(d, ROOT)); continue
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(s, d); log["copied"].append(os.path.relpath(d, ROOT))
json.dump(log, open(os.path.join(ROOT, "results", "_OG_BAT_merge_log.json"), "w"), indent=1)
print(f"copied {len(log['copied'])}, skipped (already existed) {len(log['skipped_existing'])}")
