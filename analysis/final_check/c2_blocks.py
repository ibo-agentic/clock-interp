"""Table 3, reverse block, role isolation (Section 4.2) from raw knockout files."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403


def load(path, cell):
    r = rows(*path.split('/'))
    return load_cell(r, textfield='raw', Nf='N', Hf='H', Lf='lead', where=lambda x: x['cell'] == cell)


def col(c, f, keys=None):
    return {k: c[k][f] for k in (keys or c)}


KO = {m: f'results/mech_e3/{m}/e3d_knockout.csv' for m in
      ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it', 'qwen2.5-vl-7b']}

print('== Table 3 (all layers), leak label on 432')
for m, p in KO.items():
    I, B, R = load(p, 'intact'), load(p, 'H_all'), load(p, 'random_all')
    assert set(I) == set(B) == set(R) and len(I) == 432
    par = [k for k in I if I[k]['parsed']]
    print(f'\n{m}: unparsed intact {432-len(par)} block {sum(not s["parsed"] for s in B.values())} random {sum(not s["parsed"] for s in R.values())};'
          f' same unparsed keys under block: {all(I[k]["parsed"] == B[k]["parsed"] for k in I)}')
    li, lb, lr = count(I, 'leak'), count(B, 'leak'), count(R, 'leak')
    print(f'  leaks {li} -> {lb} ({lr}); cut {100*(li-lb)/li:.2f}%  random cut {100*(li-lr)/li:.2f}%')
    mi, mb, mr = count(I, 'minute_ok'), count(B, 'minute_ok'), count(R, 'minute_ok')
    print(f'  minute ok {mi} {mb} {mr}')
    for seed in (12345, 0, 7):
        a = ci_mean_diff(col(B, 'minute_ok'), col(I, 'minute_ok'), seed=seed)
        b = ci_mean_diff(col(R, 'minute_ok'), col(I, 'minute_ok'), seed=seed)
        c = ci_mean_diff(col(B, 'minute_ok'), col(R, 'minute_ok'), seed=seed)
        print(f'  seed {seed}: block-none {fmt(a)} | random-none {fmt(b)} | block-random {fmt(c)}')
    d = ci_mean_diff(col(I, 'leak'), col(B, 'leak'))
    print('  leak reduction per trial (points)', fmt(d), ' share removed', fmt(ci_share_removed(col(I, 'leak'), col(B, 'leak'))))
    g = ci_mean_diff(col(B, 'minute_ok', par), col(I, 'minute_ok', par))
    print(f'  on {len(par)} intact-parsed keys: gain {fmt(g)}')
    wi, wb = count(I, 'whole'), count(B, 'whole')
    print(f'  whole {wi} -> {wb}  ({100*(wb-wi)/432:+.2f} points), {fmt(ci_mean_diff(col(B,"whole"), col(I,"whole")))}; random whole {count(R,"whole")}')
    print(f'  role errors 390: {count(I,"rb")} -> {count(B,"rb")} ({count(R,"rb")}); one-way {count(I,"one_way")} swaps {count(I,"swap")} -> {count(B,"one_way")}/{count(B,"swap")}')
    # changed replies
    print(f'  replies changed by block {sum(I[k]["raw"] != B[k]["raw"] for k in I)}, by random {sum(I[k]["raw"] != R[k]["raw"] for k in I)}')

print('\n== reverse block (N_all)')
for m, p in [('qwen2.5-vl-3b', KO['qwen2.5-vl-3b']), ('internvl3-2b', KO['internvl3-2b']),
             ('gemma-3-4b-it', 'results/mech_e3_Nblock/gemma-3-4b-it/e3d_knockout.csv')]:
    I, Nn = load(p, 'intact'), load(p, 'N_all')
    d = ci_mean_diff(col(Nn, 'minute_ok'), col(I, 'minute_ok'))
    ch = sum(I[k]['raw'] != Nn[k]['raw'] for k in I)
    print(f'{m}: minute acc change {fmt(d)}; replies changed {ch}/432 = {100*ch/432:.2f}%; leaks {count(I,"leak")}->{count(Nn,"leak")}')

print('\n== role isolation')
for m in ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']:
    p = f'results/mech_e3_roleiso/{m}/e3d_roleiso.csv'
    cells = {c: load(p, c) for c in ['intact', 'H_all', 'mirror', 'both', 'random_mirror', 'random_both']}
    I = cells['intact']
    keys = [k for k in I if I[k]['parsed']]
    ko = load(KO[m], 'intact')
    koH = load(KO[m], 'H_all')
    print(f'\n{m}: parsed intact {len(keys)}; V1 identical to E3d: intact {sum(I[k]["raw"]==ko[k]["raw"] for k in I)}/432, H_all {sum(cells["H_all"][k]["raw"]==koH[k]["raw"] for k in I)}/432')
    for sub, ks in [('parsed-intact', keys), ('all', list(I))]:
        sw = {c: sum(1 for k in ks if cells[c][k]['leak'] and cells[c][k]['hh'] % 12 == k[0] % 12) for c in cells}
        ow = {c: sum(1 for k in ks if cells[c][k]['leak'] and cells[c][k]['hh'] % 12 == k[1] % 12) for c in cells}
        wh = {c: sum(cells[c][k]['whole'] for k in ks) for c in cells}
        print(f'  [{sub} n={len(ks)}] full swaps (leak label) {sw}')
        print(f'      one-way {ow}')
        print(f'      whole {wh}')
        for c in ['H_all', 'both', 'random_mirror', 'random_both']:
            d = ci_mean_diff(col(cells[c], 'whole', ks), col(I, 'whole', ks))
            print(f'      whole {c} - intact {fmt(d)}')
        print('      both - H_all', fmt(ci_mean_diff(col(cells['both'], 'whole', ks), col(cells['H_all'], 'whole', ks))))
        hi = sum(cells['intact'][k]['hour_ok'] for k in ks if I[k]['parsed'])
        hm = sum(cells['mirror'][k]['hour_ok'] for k in ks if cells['mirror'][k]['parsed'])
        print(f'      hour ok intact {hi} mirror {hm}; mirror-intact {fmt(ci_mean_diff(col(cells["mirror"], "hour_ok", ks), col(I, "hour_ok", ks)))}')
        okH = [k for k in ks if I[k]['hour_ok']]
        print('      R-4 keep', {c: f'{100*sum(cells[c][k]["hour_ok"] for k in okH)/len(okH):.1f}' for c in ['mirror', 'both']})
    print('  replies changed vs intact', {c: sum(cells[c][k]['raw'] != I[k]['raw'] for k in I) for c in cells})
