"""Section 4.4 image numbers: probe, final-answer minute rate, role-error share, permutation baseline."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403
import warnings

warnings.filterwarnings('ignore')
MODELS = ['qwen2.5-vl-3b', 'qwen2.5-vl-7b', 'internvl3-2b', 'internvl3-8b', 'gemma-3-4b-it', 'gemma-3-12b-it']


def arrays(model):
    r = rows('results', model, 'results.csv')
    H = np.array([int(a['true_hour']) % 12 for a in r])
    m = np.array([int(a['true_minute']) for a in r])
    p = [parse(a['raw_answer'].replace('**', '')) for a in r]
    ph = np.array([x[0] % 12 if x else -99 for x in p])
    pm = np.array([x[1] if x else -99 for x in p])
    return H, m, ph, pm


def classes(H, m, ph, pm, rule, tol=3):
    """rule 'geom': hour hand read as a minute (5 x hour position) within tol; 'number': paper Section 3 (minute = 5H or H)."""
    parsed = ph >= 0
    correct = parsed & (ph == H) & (pm == m)
    N = np.round(m / 5).astype(int) % 12
    if rule == 'geom':
        target = 5 * (H + m / 60)
        t = np.round(target) if tol == 0 else target
        d = np.abs(pm - t) % 60
        near = parsed & (np.minimum(d, 60 - d) <= tol)
        dm = np.abs(m - t) % 60
        swap = near & ~correct & (ph == N) & (N != H)
        leak = near & ~correct & (ph == H) & ~(np.minimum(dm, 60 - dm) <= tol)
        return correct, swap, leak
    Hn = np.where(H == 0, 12, H)
    slot = parsed & ((pm == 5 * H) | (pm == Hn))
    amb = (N == H) | (m == 5 * H) | (m == Hn)
    rb = slot & ~correct & ~amb
    return correct, rb & (ph == N), rb & (ph != N)


print('== role errors as a share of wrong direct answers, 500 clocks')
for model in MODELS:
    H, m, ph, pm = arrays(model)
    for rule, tol in [('geom', 3), ('geom', 0), ('number', None)]:
        c, s, l = classes(H, m, ph, pm, rule, tol)
        wrong = len(H) - c.sum()
        print(f'  {model:15s} {rule:6s} tol={tol}: ({s.sum()}+{l.sum()}) / {wrong} = {100*(s.sum()+l.sum())/wrong:.2f}% of errors; {100*(s.sum()+l.sum())/len(H):.2f}% of all images')
    # permutation of the predictions across images
    rng = np.random.default_rng(1)
    tot = []
    for _ in range(2000):
        idx = rng.permutation(len(H))
        c, s, l = classes(H, m, ph[idx], pm[idx], 'geom', 3)
        tot.append((s | l).mean())
    print(f'      permutation baseline: mean {100*np.mean(tot):.2f}%  95th pct {100*np.percentile(tot, 95):.2f}%')

print('\n== probe (my own refit) and final-answer minute rate on the 480 probe clocks')
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

PROBE = {'qwen2.5-vl-3b': 'probe_output/activations', 'internvl3-2b': 'internvl3_rerun_probe_results/probe_output/activations/internvl3-2b',
         'gemma-3-4b-it': 'probe_output/activations/gemma-3-4b-it'}
for model, d in PROBE.items():
    idx = rows(*d.split('/'), 'index.csv')
    X = np.load(os.path.join(ROOT, d, 'hidden_last.npy'), mmap_mode='r')
    n = len(idx)
    right = 0
    for a in idx:
        p = parse(a['raw_answer'].replace('**', ''))
        right += bool(p) and p[1] == int(a['true_minute'])
    ang = np.radians(np.array([float(a['minute_angle_deg']) for a in idx]))
    yr = np.stack([np.sin(ang), np.cos(ang)], 1)
    yc = np.array([int(a['minute_number']) for a in idx])
    cv = KFold(5, shuffle=True, random_state=0)
    res = []
    for layer in range(X.shape[1]):
        A = np.array(X[:, layer, :], dtype=np.float64)
        A[~np.isfinite(A)] = 0
        A = A[:, A.var(0) > 0]
        if A.shape[1] == 0:
            continue
        k = min(100, A.shape[1])
        pred = cross_val_predict(make_pipeline(StandardScaler(), PCA(k, random_state=0), Ridge(alpha=10.0)), A, yr, cv=cv)
        res.append((r2_score(yr, pred), layer, A, k))
    r2, layer, A, k = max(res, key=lambda t: t[0])
    pred = cross_val_predict(make_pipeline(StandardScaler(), PCA(k, random_state=0), LogisticRegression(max_iter=2000)), A, yc, cv=cv)
    print(f'  {model}: activations {X.shape}, rows {n}; final answer minute right {right}/{n} = {100*right/n:.2f}%; best-R2 layer {layer} (R2 {r2:.3f}) -> accuracy {100*(pred == yc).mean():.2f}%')
    print('     minute classes', sorted(collections.Counter(yc).items())[:3], '... clocks', n)
