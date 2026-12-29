"""Table 4, Figure 2, Figure 3 (window sweep) from raw files."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403

SMALL = ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']


def col(c, f):
    return {k: c[k][f] for k in c}


def load(r, pred):
    return load_cell(r, textfield='raw', Nf='N', Hf='H', Lf='lead', where=pred)


print('== Table 4 (held-out)')
for m in SMALL:
    r = rows('results', 'lw1', m, 'lw1_heldout.csv')
    cells = {c: load(r, lambda x, c=c: x['cell'] == c) for c in ['intact', 'H_all', 'H_win', 'rand_win']}
    I, A, W, R = (cells[c] for c in ['intact', 'H_all', 'H_win', 'rand_win'])
    print(f'\n{m}: n', [len(c) for c in cells.values()], 'unparsed', [sum(not s['parsed'] for s in c.values()) for c in cells.values()],
          'window', sorted({(x['start'], x['end']) for x in r if x['cell'] == 'H_win'}))
    print('  role errors 390 none/all/win/rand:', [count(c, 'rb') for c in (I, A, W, R)])
    sh = ci_share_removed({k: s['rb'] for k, s in I.items() if s['scored']}, {k: W[k]['rb'] for k, s in I.items() if s['scored']})
    print('  share removed window', fmt(sh), ' all-layer', f"{100*(count(I,'rb')-count(A,'rb'))/count(I,'rb'):.2f}",
          ' diff', f"{100*(count(W,'rb')-count(A,'rb'))/count(I,'rb'):.2f}", ' window/all-layer removal ratio', f"{(count(I,'rb')-count(W,'rb'))/(count(I,'rb')-count(A,'rb')):.3f}")
    print('  window-random minute: key boot', fmt(ci_mean_diff(col(W, 'minute_ok'), col(R, 'minute_ok'), by_key=True)),
          '| cluster', fmt(ci_mean_diff(col(W, 'minute_ok'), col(R, 'minute_ok'))))
    print('  random-none minute', fmt(ci_mean_diff(col(R, 'minute_ok'), col(I, 'minute_ok'), by_key=True)))
    print('  minute ok', [count(c, 'minute_ok') for c in (I, A, W, R)], 'whole', [count(c, 'whole') for c in (I, A, W, R)])
    wrong = [s for s in W.values() if not s['minute_ok']]
    print(f"  window: wrong minutes {len(wrong)}, of which role errors (all keys, mm in 5H/H) {sum(s['mm'] in (5*(s['H']%12), s['H']) for s in wrong if s['parsed'])},"
          f" role errors on scored {sum(s['rb'] for s in wrong)}, not role errors {sum(not s['rb'] for s in wrong)}")
    print('  held-out prompt sample:', r[0].get('prompt', '(no prompt column)'))

print('\n== Figure 2 / discovery windows (original prompts)')
for m in SMALL:
    if m == 'gemma-3-4b-it':
        r = rows('results', 'lw1', m, 'lw1_discovery.csv')
        cellnames = sorted({x['cell'] for x in r}, key=lambda c: int(c.split('win')[1].split('-')[0]))
        base = None
    else:
        r = rows('results', 'mech_e3', m, 'e3d_knockout.csv')
        cellnames = ['intact', 'H_all'] + [f'H_win{s}-{s+4}' for s in range(0, 36, 4) if any(x['cell'] == f'H_win{s}-{s+4}' for x in r)]
    out = {}
    for c in cellnames:
        d = load(r, lambda x, c=c: x['cell'] == c)
        out[c] = (count(d, 'rb'), len(d))
    print(m, out)

print('\n== window sweep')
for m in SMALL:
    d = os.path.join('results', 'window_sweep', m)
    disc = rows(d, 'sweep_discovery_replies.csv')
    held = rows(d, 'sweep_heldout_replies.csv')
    print(f'\n{m}: discovery rows {len(disc)} held {len(held)} cols {list(disc[0].keys())}')
    print('  heldout summary cols', list(rows(d, 'sweep_heldout.csv')[0].keys()))
    for x in rows(d, 'sweep_heldout.csv')[:3]:
        print('   ', x)
