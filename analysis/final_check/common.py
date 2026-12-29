"""Own parser, scoring and bootstrap for the final numbers check (part 2).

Written from the definitions in Section 3 of the paper. Imports NO project code.
Run every script with:  python -I -X utf8 analysis/final_check/<script>.py
"""
import collections
import csv
import os
import random
import re
import site
import sys

sys.path.append(site.getusersitepackages())
import numpy as np  # noqa: E402

csv.field_size_limit(10**9)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'results')

LEADS = ['', 'Consider a standard 12-hour analog clock.', 'Here is a question about reading a clock.']
TAIL = 'What time does the clock show? Answer only in HH:MM format.'


def rows(*parts):
    p = os.path.join(ROOT, *parts)
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


TIME = re.compile(r'(\d{1,2}):(\d{2})')


def parse(text):
    """First HH:MM in the reply -> (hour, minute) or None."""
    m = TIME.search(text or '')
    return (int(m.group(1)), int(m.group(2))) if m else None


def truth(N, H):
    return H, (N % 12) * 5


def scored_key(N, H):
    return not (N % 12 == H % 12 or H == (N % 12) * 5)


def score(N, H, text):
    """All per-reply flags, from the paper's definitions only."""
    p = parse(text)
    s = dict(parsed=p is not None, N=N, H=H, minute_ok=False, hour_ok=False, whole=False,
             rb=False, swap=False, one_way=False, rb_other=False, leak=False, hh=None, mm=None,
             scored=scored_key(N, H))
    if p is None:
        return s
    hh, mm = p
    th, tm = truth(N, H)
    s['hh'], s['mm'] = hh, mm
    s['minute_ok'] = mm == tm
    s['hour_ok'] = hh % 12 == th % 12
    s['whole'] = s['minute_ok'] and s['hour_ok']
    in_slot = mm in (5 * (H % 12), H)
    s['rb'] = s['scored'] and not s['whole'] and in_slot
    if s['rb']:
        if hh % 12 == N % 12:
            s['swap'] = True
        elif hh % 12 == H % 12:
            s['one_way'] = True
        else:
            s['rb_other'] = True
    s['leak'] = (not s['minute_ok']) and mm == 5 * (H % 12)
    return s


def count(cell, field, only=None):
    return sum(1 for k, s in cell.items() if s[field] and (only is None or only(k, s)))


def clusters(keys):
    """keys are (N, H, lead). Return {(N,H): [keys]}."""
    d = collections.OrderedDict()
    for k in sorted(keys):
        d.setdefault((k[0], k[1]), []).append(k)
    return d


def boot_matrix(values_by_key, fields=1):
    """Sum per (N,H) cluster -> array [n_clusters, fields] and sizes."""
    c = clusters(values_by_key)
    a = np.array([[sum(values_by_key[k][i] for k in ks) for i in range(fields)] for ks in c.values()], float)
    n = np.array([len(ks) for ks in c.values()], float)
    return a, n


def ci_mean_diff(a_by_key, b_by_key, n_boot=10000, seed=12345, by_key=False):
    """Mean of (a-b) over keys in points, with a 95% percentile interval."""
    keys = sorted(a_by_key)
    d = {k: (float(a_by_key[k]) - float(b_by_key[k]),) for k in keys}
    if by_key:
        s = np.array([d[k][0] for k in keys])[:, None]
        n = np.ones(len(keys))
    else:
        s, n = boot_matrix(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    bs = s[idx, 0].sum(1) / n[idx].sum(1)
    return (100 * s[:, 0].sum() / n.sum(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5))


def ci_share_removed(without_by_key, with_by_key, n_boot=10000, seed=12345):
    """(errors without - errors with)/errors without, cluster bootstrap over (N,H), percent."""
    d = {k: (float(without_by_key[k]), float(with_by_key[k])) for k in without_by_key}
    s, n = boot_matrix(d, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    wo = s[idx, 0].sum(1)
    wi = s[idx, 1].sum(1)
    ok = wo > 0
    bs = (wo[ok] - wi[ok]) / wo[ok]
    est = (s[:, 0].sum() - s[:, 1].sum()) / s[:, 0].sum()
    return (100 * est, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5))


def load_cell(rowlist, textfield='raw_output', Nf='position', Hf='hour', Lf='lead_in_id', where=None):
    """-> {(N,H,lead): score dict}; also records duplicates and empty replies in .stats."""
    out = {}
    dups = 0
    empty = 0
    for r in rowlist:
        if where and not where(r):
            continue
        k = (int(r[Nf]), int(r[Hf]), int(r[Lf]))
        if k in out:
            dups += 1
        if not (r[textfield] or '').strip():
            empty += 1
        s = score(k[0], k[1], r[textfield])
        s['raw'] = r[textfield]
        s['prompt'] = r.get('prompt')
        out[k] = s
    load_cell.last = dict(rows=len(out) + dups, dups=dups, empty=empty,
                          unparsed=sum(1 for s in out.values() if not s['parsed']))
    return out


def fmt(x):
    return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'
