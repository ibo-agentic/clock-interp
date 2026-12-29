"""Table C1 and the precision paragraph."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float('nan')


def cci(diff_by_cluster, n_boot=10000, seed=0):
    """diff_by_cluster: {cluster: [values]} -> mean and percentile CI (cluster bootstrap)."""
    s = np.array([sum(v) for v in diff_by_cluster.values()], float)
    n = np.array([len(v) for v in diff_by_cluster.values()], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (n_boot, len(n)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def whole_right(raw, N, H):
    p = parse(raw.replace('**', ''))
    return bool(p) and p[0] % 12 == H % 12 and p[1] == (N % 12) * 5


print('== description transplant (Qwen 3B)')
r = rows('results', 'mech_e3', 'qwen2.5-vl-3b', 'e3e_transplant.csv')
desc = {a['filename']: a for a in rows('results', 'qwen2.5-vl-3b', 'describe.csv')}
for var in ['verbatim_description', 'conv_question', 'describe_style']:
    x = [a for a in r if a['variant'] == var]
    mine = [whole_right(a['raw'], int(a['N']), int(a['H'])) for a in x]
    wi = []
    for a in x:
        d = desc[a['filename']]
        p = parse(d['raw_answer'])
        wi.append(bool(p) and p[0] % 12 == int(d['true_hour']) % 12 and p[1] == int(d['true_minute']))
    cl = collections.defaultdict(list)
    for a, o, w in zip(x, mine, wi):
        cl[(a['N'], a['H'])].append((not o) - (not w))
    cl2 = {i: [(not o) - (not w)] for i, (o, w) in enumerate(zip(mine, wi))}
    a1, a2 = cci(cl), cci(cl2)
    print(f'  {var}: n {len(x)} wrong without image {100*(1-mean(mine)):.1f}% with {100*(1-mean(wi)):.1f}% diff {100*a1[0]:+.1f} cluster(N,H) [{100*a1[1]:.1f},{100*a1[2]:.1f}] per-clock [{100*a2[1]:.1f},{100*a2[2]:.1f}]')
print('  clusters (N,H):', len({(a["N"], a["H"]) for a in r}))

print('\n== swap patching (N span) and restoration')
for m in ['qwen2.5-vl-3b', 'internvl3-2b']:
    r = rows('results', 'mech_e3', m, 'e3b_swap.csv')
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in r:
        g[(a['kind'], int(a['layer']), a['group'])][(a['N'], a['H'])].append(float(a['shift']))
    layers = sorted({k[1] for k in g})
    met = []
    for L in layers:
        est, lo, hi = cci(g[('swap', L, 'N')], 2000)
        ctrls = []
        for k in g:
            if k[1] == L and k[0] in ('random', 'same_answer'):
                v = mean(x for c in g[k].values() for x in c)
                ctrls.append(abs(v))
        best = max(ctrls)
        met.append((L, round(est, 2), round(best, 2), lo > 0 and est - best >= 1))
    print(f'  {m}: N-span rule met at {sum(t[3] for t in met)} of {len(met)} layers', [t[:3] for t in met if not t[3]])
    r = rows('results', 'mech_e3', m, 'e3c_restoration.csv')
    g = collections.defaultdict(lambda: [0, 0])
    for a in r:
        k = (a['kind'], a['variant'], int(a['layer']), a['group'], a['baseline_ok'])
        g[k][0] += a['ok'] == 'True'
        g[k][1] += 1
    cells = {(k[2], k[3]): (v[0] / v[1], v[1]) for k, v in g.items() if k[0] == 'right2wrong' and k[1] == 'source' and k[4] == 'False'}
    best = max(cells.items(), key=lambda t: t[1][0])
    print(f'  restoration: {len(cells)} cells; best {100*best[1][0]:.1f}% of {best[1][1]} at layer {best[0][0]} group {best[0][1]}')
    L, grp = best[0]
    ctr = {(k[0], k[1], k[3], 'base_ok=' + k[4]): round(100 * v[0] / v[1], 1) for k, v in g.items() if k[2] == L and k[4] == 'False'}
    print('     controls (wrong runs) at that layer:', ctr)
    ok = []
    for (L, grp), (rate, n) in cells.items():
        c = [100 * v[0] / v[1] for k, v in g.items() if k[2] == L and k[4] == 'False' and (k[0] == 'wrong2wrong' and k[1] == 'source' or k[1] == 'random_position')]
        if 100 * rate >= 50 and 100 * rate - max(c) >= 25:
            ok.append((L, grp, round(100 * rate, 1), round(max(c), 1)))
    print('     cells meeting the rule:', ok)

print('\n== hour 12: minute-accuracy gap, H != 12 minus H = 12')
for m in ['qwen2.5-vl-3b', 'qwen2.5-vl-7b', 'internvl3-2b']:
    r = rows('results', 'mech_e3', m, 'e3f_forms.csv')
    out = {}
    for cond in sorted({(a['formN'], a['formH']) for a in r}):
        x = [a for a in r if (a['formN'], a['formH']) == cond]
        acc = lambda s: 100 * mean(bool(parse(a['raw'])) and parse(a['raw'])[1] == (int(a['N']) % 12) * 5 for a in s)
        h12 = [a for a in x if a['H'] == '12']
        other = [a for a in x if a['H'] != '12']
        out[cond] = (round(acc(other) - acc(h12), 1), len(h12), len(other), round(acc(h12), 1), round(acc(other), 1))
    print(' ', m, out)

print('\n== image block (InternVL3-2B), machinery check')
e1 = rows('results', 'mech_e1', 'internvl3-2b', 'e1_trials.csv')
to = [a for a in rows('results', 'internvl3-2b', 'conversion_test.csv') if a['condition'] == 'text_only']
txt = 100 * mean(bool(parse(a['raw_output'])) and parse(a['raw_output'])[1] == int(a['truth_minute']) for a in to)
for qs in ['A', 'B']:
    for cell in ['intact', 'all']:
        x = [a for a in e1 if a['cond'] == 'matching_clock' and a['cell'] == cell and a['qset'] in ((qs,) if cell == 'all' else ('-',))]
        if not x:
            continue
        acc = 100 * mean(bool(parse(a['raw'])) and parse(a['raw'])[1] == (int(a['N']) % 12) * 5 for a in x)
        print(f'  qset {qs} {cell}: n {len(x)} minute acc {acc:.2f}; text-only {txt:.2f}; gap {abs(acc-txt):.2f}')

print('\n== image-token patching, standard variant')
e2 = [a for a in rows('results', 'mech_e2', 'internvl3-2b', 'e2_trials.csv') if a['variant'] == 'standard']
g = collections.defaultdict(dict)
for a in e2:
    g[(int(a['layer']), a['set'], a['cond'])][a['pair']] = a['follow_B'] == 'True'
for L in [0, 3, 7, 10, 14, 17, 21, 24]:
    mh, c1 = g[(L, 'minute_hand', 'real_B')], g[(L, 'minute_hand', 'same_minute_C')]
    d = cci({p: [mh[p] - c1[p]] for p in mh})
    ot, oc = g[(L, 'other', 'real_B')], g[(L, 'other', 'same_minute_C')]
    hh, hc = g[(L, 'hour_hand', 'real_B')], g[(L, 'hour_hand', 'same_minute_C')]
    d2 = cci({p: [(mh[p] - c1[p]) - (ot[p] - oc[p])] for p in mh})
    print(f'  layer {L:2d}: minute-hand minus control {100*d[0]:+.1f} [{100*d[1]:.0f},{100*d[2]:.0f}]; other-region {100*mean(ot[p]-oc[p] for p in ot):+.1f}; hour-hand {100*mean(hh[p]-hc[p] for p in hh):+.1f}; minus other {100*d2[0]:+.1f} [{100*d2[1]:.0f},{100*d2[2]:.0f}]')

print('\n== styled clocks and photos (P1-P6)')
SM = ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']


def exact_hour_min(folder):
    r = rows('results', folder, 'results.csv')
    ex = hr = 0
    for a in r:
        p = parse(a['raw_answer'].replace('**', ''))
        if p:
            h = p[0] % 12 == int(a['true_hour']) % 12
            hr += h
            ex += h and p[1] == int(a['true_minute'])
    return len(r), 100 * ex / len(r), 100 * hr / len(r)


cells = [f'{m}_{s}' for m in SM for s in ['s1_thin', 's2_ticks']] + ['qwen2.5-vl-7b_s2_ticks']
print('  P1 exact %:', {c: round(exact_hour_min(c)[1], 1) for c in cells})
print('  P6 photos (n, exact %, hour %):', {m: tuple(round(v, 1) for v in exact_hour_min(m + '_photos')) for m in SM + ['qwen2.5-vl-7b', 'internvl3-8b']})


def conv(path, cond):
    out = {}
    for a in rows(*path):
        if a['condition'] == cond:
            p = parse(a['raw_output'].replace('**', ''))
            N, H = int(a['position']), int(a['hour'])
            mm = p[1] if p else None
            out[(N, H, a['lead_in_id'])] = (mm == int(a['truth_minute']), (mm is not None and mm != int(a['truth_minute']) and mm == 5 * (H % 12)))
    return out


blank_g = conv(('results', 'gemma-3-4b-it', 'conversion_test.csv'), 'blank')
for m in SM:
    text = conv(('results', m, 'conversion_test.csv'), 'text_only')
    std = conv(('results', m, 'conversion_test.csv'), 'matching_clock')
    std_leak = sum(v[1] for v in std.values())
    for s in ['s1_thin', 's2_ticks']:
        x = conv(('results', m, f'conversion_test_{s}.csv'), 'matching_clock')
        D = sum(x[k][0] and not text[k][0] for k in x) - sum(text[k][0] and not x[k][0] for k in x)
        lk = sum(v[1] for v in x.values())
        print(f'  P2/P5 {m} {s}: D = {D:+d}; matching leaks {lk} of standard {std_leak} ({100*lk/std_leak:.0f}%), bar {int(np.ceil(0.7*std_leak))}')
        if m == 'gemma-3-4b-it':
            cl = collections.defaultdict(list)
            for k in x:
                cl[(k[0], k[1])].append(x[k][0] - blank_g[k][0])
            d = cci(cl)
            d2 = cci({k: [x[k][0] - blank_g[k][0]] for k in x})
            print(f'     P3 per-key CI [{100*d2[1]:.1f},{100*d2[2]:.1f}]')
            print(f'     P3 matching minus blank {100*d[0]:+.2f} [{100*d[1]:.1f},{100*d[2]:.1f}]')


def desc_minute(path):
    r = rows(*path)
    return 100 * mean(a['said_minute_number_tolerant' if 'said_minute_number_tolerant' in a else 'said_minute_number'].split('.')[0] == a['true_minute_number'] for a in r), len(r), list(r[0])


print('  P4 described minute number correct %:', round(desc_minute(('results', 'qwen2.5-vl-7b', 'describe.csv'))[0], 2), '->', round(desc_minute(('results', 'qwen2.5-vl-7b_s2_ticks', 'describe.csv'))[0], 2))

print('\n== precision: InternVL3-2B cell A minute accuracy and whole-time gain by run')
for name, path, filt, col, Nf, Hf in [
        ('final round (behaviour run)', ('results', 'final', 'internvl3-2b', 'final_clock.csv'), lambda a: a['cell'] == 'A', 'raw_output', 'position', 'hour'),
        ('conversion_test text_only', ('results', 'internvl3-2b', 'conversion_test.csv'), lambda a: a['condition'] == 'text_only', 'raw_output', 'position', 'hour'),
        ('all-layer test intact', ('results', 'mech_e3', 'internvl3-2b', 'e3d_knockout.csv'), lambda a: a['cell'] == 'intact', 'raw', 'N', 'H'),
        ('role isolation intact', ('results', 'mech_e3_roleiso', 'internvl3-2b', 'e3d_roleiso.csv'), lambda a: a['cell'] == 'intact', 'raw', 'N', 'H')]:
    x = [a for a in rows(*path) if filt(a)]
    acc = 100 * mean(bool(parse(a[col])) and parse(a[col])[1] == (int(a[Nf]) % 12) * 5 for a in x)
    print(f'  {name}: {acc:.2f}% ({len(x)})')
r = rows('results', 'mech_e3_roleiso', 'internvl3-2b', 'e3d_roleiso.csv')
w = {c: sum(whole_right(a['raw'], int(a['N']), int(a['H'])) for a in r if a['cell'] == c) for c in ['intact', 'H_all']}
print('  role-iso run whole', w, f"gain {100*(w['H_all']-w['intact'])/432:.2f} points")
