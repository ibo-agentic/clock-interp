"""No-clobber merge of the GE3dN zip (reverse control + role isolation, match_GE3dN_results/) into results/. Never overwrites; existing targets are skipped and logged.
usage: python analysis/merge_GE3dN.py -> results/_GE3dN_merge_log.json"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "match_GE3dN_results")
COPY = [("results", "results"), ("logs", "results/mech_e3_roleiso/GE3dN_logs")]
FILES = [("STATUS.txt", "results/mech_e3_roleiso/GE3dN_STATUS.txt"), ("status.json", "results/mech_e3_roleiso/GE3dN_status.json"), ("env.txt", "results/mech_e3_roleiso/GE3dN_env.txt")]
log = {"copied": [], "skipped_existing": []}
pairs = list(FILES)
for s, d in COPY:
    for dp, _, fs in os.walk(os.path.join(SRC, s)):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), os.path.join(SRC, s))
            pairs.append((os.path.join(s, rel), os.path.join(d, rel)))
for s, d in pairs:
    sp, dp = os.path.join(SRC, s), os.path.join(ROOT, d)
    if os.path.exists(dp):
        log["skipped_existing"].append(d); continue
    os.makedirs(os.path.dirname(dp), exist_ok=True)
    shutil.copy2(sp, dp); log["copied"].append(d)
json.dump(log, open(os.path.join(ROOT, "results", "_GE3dN_merge_log.json"), "w"), indent=1)
print(f"copied {len(log['copied'])}, skipped (already existed) {len(log['skipped_existing'])}")
