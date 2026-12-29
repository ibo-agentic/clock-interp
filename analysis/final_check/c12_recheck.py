"""Second computation of the items that were not MATCH."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403


def share_ci(a, b, seed):
    """a, b: {(N,H,lead): 0/1 role error}. Share removed, cluster bootstrap over (N,H)."""
    cl = collections.defaultdict(lambda: [0, 0])
    for k in a:
        cl[(k[0], k[1])][0] += a[k]
        cl[(k[0], k[1])][1] += b[k]
    v = np.array(list(cl.values()), float)
    rng = np.random.default_rng(seed)
    s = v[rng.integers(0, len(v), (10000, len(v)))].sum(1)
    s = s[s[:, 0] > 0]
    x = (s[:, 0] - s[:, 1]) / s[:, 0]
    return 100 * np.percentile(x, 2.5), 100 * np.percentile(x, 97.5)


f = rows('results', 'final', 'internvl3-2b', 'final_clock.csv')
get = lambda c: {(int(a['position']), int(a['hour']), a['lead_in_id']): score(int(a['position']), int(a['hour']), a['raw_output'])['rb'] for a in f if a['cell'] == c}
A, B = get('A'), get('B')
A = {k: int(v) for k, v in A.items() if scored_key(k[0], k[1])}
B = {k: int(B[k]) for k in A}
print('Table 2 InternVL B vs A: counts', sum(A.values()), sum(B.values()), 'paper CI 83.5-98.1')
print('  seeds', [tuple(round(x, 2) for x in share_ci(A, B, s)) for s in range(8)])
lw = rows('results', 'lw1', 'internvl3-2b', 'lw1_heldout.csv')
get = lambda c: {(int(a['N']), int(a['H']), a['lead']): int(score(int(a['N']), int(a['H']), a['raw'])['rb']) for a in lw if a['cell'] == c}
I, W = get('intact'), get('H_win')
I = {k: v for k, v in I.items() if scored_key(k[0], k[1])}
W = {k: W[k] for k in I}
print('Table 4 InternVL window share: counts', sum(I.values()), sum(W.values()), 'paper CI 48.0-73.9')
print('  seeds', [tuple(round(x, 2) for x in share_ci(I, W, s)) for s in range(8)])

print('\ncells E/F: keys where 5*(H mod 12) or H equals the given minute N')
amb = [(n, h) for n in range(1, 13) for h in range(1, 13) if scored_key(n, h) and n != h and n in (5 * (h % 12), h)]
print('  (N,H) scored and not N=H:', amb)
for m in ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it', 'qwen2.5-vl-7b']:
    r = rows('results', 'lookalike', m, 'lookalike.csv')
    out = {}
    for c in 'EF':
        hit = 0
        for a in r:
            N, H = int(a['position']), int(a['hour'])
            p = parse(a['raw_output'])
            if a['cell'] == c and (N, H) in amb and p and p[1] == N and p[0] % 12 != H % 12:
                hit += 1
        out[c] = hit
    print(' ', m, 'answers with the CORRECT minute counted as a role error:', out)
