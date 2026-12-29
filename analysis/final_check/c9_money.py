"""Money and eggs tasks (Section 4.4), own labels."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403

PAT = {'money': r'\$?\s*(\d{1,3})\.(\d{2})', 'eggs': r'(\d{1,2})\s*[-\u2013]\s*(\d{1,3})'}
for m in ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it', 'qwen2.5-vl-7b']:
    for task in ['money', 'eggs']:
        path = os.path.join(ROOT, 'results', 'final', m, f'final_{task}.csv')
        if not os.path.exists(path):
            continue
        r = rows('results', 'final', m, f'final_{task}.csv')
        k = 5 if task == 'money' else 12
        for cell in ['RC', 'RN', 'IC', 'IN']:
            x = [a for a in r if a['cell'] == cell]
            parsed = rb = n = right = swap = 0
            for a in x:
                u, v = int(a['u']), int(a['v'])
                amb = (u == v or u == k * v)
                t = re.search(PAT[task], a['raw_output'].replace('*', ''))
                if t:
                    parsed += 1
                    s1, s2 = int(t.group(1)), int(t.group(2))
                    ok = s1 == u and s2 == k * v
                    right += ok
                if not amb:
                    n += 1
                    if t and not ok and s2 in (u, k * u):
                        rb += 1
                        swap += s1 in (v, k * v) and s1 != u
            print(f'{m:15s} {task:5s} {cell}: rows {len(x)} keys {len({(a["u"], a["v"]) for a in x})} parsed {parsed} ({100*parsed/len(x):.1f}%) correct {right} role errors {rb} of {n} non-ambiguous (swaps {swap})')
