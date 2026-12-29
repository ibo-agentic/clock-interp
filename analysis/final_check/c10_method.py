"""Section 3 claims checked on the stored replies: the block cannot change the hour slot."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403


def hh(a, col):
    p = parse(a[col].replace('**', ''))
    return p[0] if p else None


def check(label, table, col, idf, base_cell, cellf):
    by = collections.defaultdict(dict)
    for a in table:
        by[cellf(a)][idf(a)] = hh(a, col)
    base = by[base_cell]
    for c, d in by.items():
        if c == base_cell:
            continue
        diff = sum(1 for k, v in d.items() if k in base and v != base[k])
        if diff:
            print(f'  {label} [{c}]: hour slot differs from no-block on {diff} of {len(d)}')
    print(f'  {label}: {len(by)-1} blocked cells checked')


for d, m in [('mech_e3', 'qwen2.5-vl-3b'), ('mech_e3', 'internvl3-2b'), ('mech_e3', 'gemma-3-4b-it'), ('mech_e3', 'qwen2.5-vl-7b'), ('mech_e3_Nblock', 'gemma-3-4b-it')]:
    p = os.path.join(ROOT, 'results', d, m, 'e3d_knockout.csv')
    if os.path.exists(p):
        check(f'{d}/{m}', rows('results', d, m, 'e3d_knockout.csv'), 'raw', lambda a: (a['lead'], a['N'], a['H']), 'intact', lambda a: a['cell'])
for m in ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']:
    r = rows('results', 'lw1', m, 'lw1_heldout.csv')
    check(f'lw1/{m}', r, 'raw' if 'raw' in r[0] else 'raw_output', lambda a: (a.get('lead', a.get('lead_in_id')), a.get('N', a.get('position')), a.get('H', a.get('hour'))), 'intact', lambda a: a['cell'])
for m in sorted(os.listdir(os.path.join(ROOT, 'results', 'so4_lm_block'))):
    p = os.path.join(ROOT, 'results', 'so4_lm_block', m, 'lm_block.csv')
    if os.path.exists(p):
        r = rows('results', 'so4_lm_block', m, 'lm_block.csv')
        col = 'raw' if 'raw' in r[0] else 'raw_output'
        base = 'intact' if any(a['cell'] == 'intact' for a in r) else r[0]['cell']
        check(f'so4/{m}', r, col, lambda a: (a.get('lead', a.get('lead_in_id')), a.get('N', a.get('position')), a.get('H', a.get('hour'))), base, lambda a: a['cell'])
