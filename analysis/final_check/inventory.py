"""List every CSV under results/ with rows, columns and key-like values. Read-only."""
import os, csv, sys, collections
csv.field_size_limit(10**9)
root = sys.argv[1]
for d, _, fs in sorted(os.walk(root)):
    for f in sorted(fs):
        if not f.endswith('.csv'):
            continue
        p = os.path.join(d, f)
        with open(p, encoding='utf-8', errors='replace', newline='') as fh:
            r = csv.DictReader(fh)
            rows = list(r)
            cols = r.fieldnames or []
        print(f'{os.path.relpath(p, root)} | n={len(rows)} | {",".join(cols)}')
