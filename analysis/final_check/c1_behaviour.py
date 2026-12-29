"""Table 2, Section 4.1, abstract/intro counts, lead-in split, hour-slot split."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403

SMALL = ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']
M4 = SMALL + ['qwen2.5-vl-7b']


def cells_of(m):
    out = {}
    fc = rows('results', 'final', m, 'final_clock.csv')
    for src, name in [('A', 'A'), ('B', 'B'), ('Cp', "C'"), ('Dp', "D'"), ('C', 'Cmin'), ('D', 'Dmin')]:
        out[name] = load_cell(fc, where=lambda r: r['cell'] == src)
    la = rows('results', 'lookalike', m, 'lookalike.csv')
    for c in ['E', 'F']:
        out[c] = load_cell(la, where=lambda r: r['cell'] == c)
    wd = rows('results', 'wd1', m, 'wd1.csv')
    for c in sorted({r['cell'] for r in wd}):
        out['wd_' + c] = load_cell(wd, where=lambda r: r['cell'] == c)
    return out


if __name__ == '__main__':
    ALL = {m: cells_of(m) for m in M4}
    print('cells found:', {m: list(ALL[m]) for m in M4})
    for m in M4:
        print('\n#####', m)
        for name, c in ALL[m].items():
            rb = count(c, 'rb')
            nsc = sum(s['scored'] for s in c.values())
            n396 = {k: s for k, s in c.items() if k[0] != k[1]}
            rb396 = sum(1 for k, s in n396.items() if not s['whole'] and s['mm'] is not None and s['mm'] in (5 * (s['H'] % 12), s['H']))
            sw, ow, ot = count(c, 'swap'), count(c, 'one_way'), count(c, 'rb_other')
            nl = {k: s for k, s in c.items() if k[2] == 0}
            print(f"{name:8s} n={len(c)} unparsed={sum(not s['parsed'] for s in c.values())} scored={nsc} rb={rb} "
                  f"(swap {sw}, oneway {ow}, other {ot}) rb_on_NneH396={rb396} leak={count(c,'leak')} "
                  f"min={count(c,'minute_ok')} ({100*count(c,'minute_ok')/len(c):.2f}%) hour={count(c,'hour_ok')} "
                  f"({100*count(c,'hour_ok')/len(c):.2f}%) whole={count(c,'whole')} | nolead rb={count(nl,'rb')}/{sum(s['scored'] for s in nl.values())}")
            per = [(count({k: s for k, s in c.items() if k[2] == L}, 'rb'),
                    sum(s['parsed'] for k, s in c.items() if k[2] == L)) for L in range(3)]
            print('          by lead-in (rb, parsed of 144):', per)

    print('\n== share removed B vs A (cluster CI), 390 keys')
    for m in SMALL:
        A, B = ALL[m]['A'], ALL[m]['B']
        a = {k: s['rb'] for k, s in A.items() if s['scored']}
        b = {k: B[k]['rb'] for k in a}
        print(m, fmt(ci_share_removed(a, b)))

    print('\n== C\' / E / A\'\' as % of A; x5 anyway')
    for m in SMALL:
        A = ALL[m]['A']
        base = count(A, 'rb')
        for name in ["C'", "D'", 'E', 'F', "wd_A2", 'wd_App', 'wd_A_hour']:
            if name in ALL[m]:
                v = count(ALL[m][name], 'rb')
                print(f'  {m} {name}: {v}/{base} = {100*v/base:.2f}%')
        E = {k: s for k, s in ALL[m]['E'].items() if k[0] != k[1]}
        x5 = sum(1 for k, s in E.items() if s['mm'] is not None and s['mm'] == (k[0] % 12) * 5 and s['mm'] != k[0])
        x5b = sum(1 for k, s in E.items() if s['mm'] == (k[0] % 12) * 5)
        asis = sum(1 for k, s in E.items() if s['mm'] == k[0] % 60)
        print(f'  {m} E on 396: minute = 5*N(mod12): {x5b}; (excluding values equal to N) {x5}; minute = N as given: {asis}; of {len(E)}')

    print('\n== hour-slot split in cell A (post hoc): minute takes hour number')
    for m in SMALL:
        A = ALL[m]['A']
        sc = {k: s for k, s in A.items() if s['scored'] and s['parsed']}
        hn = [s for k, s in sc.items() if s['hh'] % 12 == k[0] % 12]
        hc = [s for k, s in sc.items() if s['hh'] % 12 == k[1] % 12]
        inslot = lambda s: s['mm'] in (5 * (s['H'] % 12), s['H'])
        print(m, 'hour slot=N:', sum(map(inslot, hn)), 'of', len(hn), '| hour correct:', sum(map(inslot, hc)), 'of', len(hc),
              '| scored parsed', len(sc))

    print('\n== hour-first vs minute-first, every wording with both orders (final/lookalike/wd1)')
    for m in SMALL:
        for a, b in [('A', 'B'), ("C'", "D'"), ('Cmin', 'Dmin'), ('E', 'F')]:
            x, y = count(ALL[m][a], 'rb'), count(ALL[m][b], 'rb')
            print(f'  {m} {a}->{b}: {x} -> {y}  removed {100*(x-y)/x if x else 0:.1f}%')
        w = [c for c in ALL[m] if c.startswith('wd_')]
        print('   wd cells', {c: count(ALL[m][c], 'rb') for c in w})

    print('\n== conversion_test text_only (leaks of 432, A 390 counts) all six')
    for m in M4 + ['internvl3-8b', 'gemma-3-12b-it']:
        ct = rows('results', m, 'conversion_test.csv')
        c = load_cell(ct, where=lambda r: r['condition'] == 'text_only')
        print(m, 'n', len(c), 'unparsed', sum(not s['parsed'] for s in c.values()), 'rb', count(c, 'rb'),
              'leak', count(c, 'leak'), 'min', count(c, 'minute_ok'), 'whole', count(c, 'whole'), load_cell.last)
        if m in ALL:
            A = ALL[m]['A']
            same = sum(1 for k in c if A[k]['raw'] == c[k]['raw'])
            samep = sum(1 for k in c if (A[k]['hh'], A[k]['mm']) == (c[k]['hh'], c[k]['mm']))
            print('     final-round A vs conversion_test text_only: same raw', same, 'same parse', samep, 'of', len(c))
