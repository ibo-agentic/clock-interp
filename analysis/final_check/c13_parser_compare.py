"""Compare my parser (first HH:MM, no clean-up) with the project's (markdown stripped first) on every stored clock reply."""
import os, sys, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403
sys.dont_write_bytecode = True
sys.path.append(ROOT)
from textnorm import normalize_reply  # noqa: E402  (project code, used only for this comparison)
csv.field_size_limit(10**9)

n = diff = 0
where = collections.Counter()
for f in glob.glob(os.path.join(ROOT, 'results', '**', '*.csv'), recursive=True):
    rel = os.path.relpath(f, ROOT).replace('\\', '/')
    if any(s in rel for s in ('rp105', 'battery', 'final_money', 'final_eggs', 'date_task', '_sens')):
        continue
    r = list(csv.DictReader(open(f, encoding='utf-8')))
    if not r:
        continue
    col = next((c for c in ('raw_output', 'raw_answer', 'raw') if c in r[0]), None)
    if not col:
        continue
    for a in r:
        n += 1
        mine = parse(a[col])
        t = re.search(r'(\d{1,2}):(\d{2})', normalize_reply(a[col]))
        theirs = (int(t[1]), int(t[2])) if t else None
        if (tuple(mine) if mine else None) != theirs:
            diff += 1
            where[rel] += 1
print(f'replies compared: {n}; parse differs: {diff}')
for k, v in where.most_common(12):
    print('  ', v, k)
