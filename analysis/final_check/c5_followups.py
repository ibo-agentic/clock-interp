"""Appendix B (B1), Appendix D (D1-D4), base-LLM numbers. Own parsers only."""
import json, os, re, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403

SMALL = ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']


def rb_from_minute(N, H, mm):
    """Role error when only a minute value is known."""
    if mm is None or not scored_key(N, H):
        return False
    return mm != (N % 12) * 5 and mm in (5 * (H % 12), H)


def key_of(r):
    return int(r['position']), int(r['hour']), int(r['lead_in_id'])


def parse_s1(t):
    p = parse(t)
    if p:
        return p[1]
    m = re.search(r'\d+', t or '')
    return int(m.group()) if m else None


def parse_s2(t):
    t = (t or '').lower()
    found = []
    for pat, f in [(r'(\d{1,2})\s*minutes?\s+past', lambda m: int(m.group(1))),
                   (r'(\d{1,2})\s*minutes?\s+to\b', lambda m: 60 - int(m.group(1))),
                   (r'quarter\s+past', lambda m: 15), (r'quarter\s+to', lambda m: 45),
                   (r'half\s+past', lambda m: 30), (r"o['’]clock", lambda m: 0)]:
        for m in re.finditer(pat, t):
            found.append((m.start(), f(m)))
    return min(found)[1] if found else None


def parse_json(t):
    t = t or ''
    objs = []
    i = 0
    dec = json.JSONDecoder(object_pairs_hook=lambda p: ('OBJ', p))
    while True:
        j = t.find('{', i)
        if j < 0:
            break
        try:
            o, end = dec.raw_decode(t[j:])
            objs.append(o)
            i = j + end
        except ValueError:
            i = j + 1
    if len(objs) != 1:
        return None
    pairs = objs[0][1]
    if sorted(k for k, v in pairs) != ['hour', 'minute']:
        return None
    vals = dict(pairs)
    for v in vals.values():
        if not ((type(v) is int and v >= 0) or (isinstance(v, str) and re.fullmatch(r'\d+', v))):
            return None
    return int(vals['minute'])


print('===== Table B1 and Appendix B')
for folder, fn, parsers in [('slot_order', 'slot_order.csv', {'A': lambda t: (parse(t) or (None, None))[1], 'S1': parse_s1, 'S2': parse_s2}),
                            ('slot_order_json', 'slot_order_json.csv', {'A': lambda t: (parse(t) or (None, None))[1], 'S2b': parse_json, 'S3': parse_json})]:
    for m in SMALL:
        d = os.path.join('results', folder, m)
        try:
            r = rows(d, fn)
        except FileNotFoundError:
            sm = rows(d, fn.replace('.csv', '_smoke.csv'))
            print(folder, m, 'NO FULL RUN; smoke parsed per cell:',
                  {c: sum(parsers[c](x['raw_output']) is not None for x in sm if x['cell'] == c) for c in parsers},
                  {c: sum(1 for x in sm if x['cell'] == c) for c in parsers})
            continue
        stored = {key_of(x): x['raw_output'] for x in rows('results', 'final', m, 'final_clock.csv') if x['cell'] == 'A'}
        sets, info = {}, {}
        for c, f in parsers.items():
            cell = {key_of(x): x['raw_output'] for x in r if x['cell'] == c}
            mm = {k: f(v) for k, v in cell.items()}
            sets[c] = {k for k, v in mm.items() if rb_from_minute(k[0], k[1], v)}
            info[c] = dict(n=len(cell), parsed=sum(v is not None for v in mm.values()),
                           pct=round(100 * sum(v is not None for v in mm.values()) / len(cell), 1), rb=len(sets[c]))
            if c == 'A':
                info[c]['identical_to_stored'] = sum(cell[k] == stored[k] for k in cell)
        print(folder, m, info)
        base = len(sets['A'])
        print('    ratios', {c: f'{len(s)}/{base}={100*len(s)/base:.1f}%' for c, s in sets.items()})
        if folder == 'slot_order_json':
            mf, hf = sets['S2b'], sets['S3']
            print(f'    overlap: minute-first {len(mf)}, also hour-first {len(mf & hf)}, only hour-first {len(hf - mf)}')

print('\n===== Table D1 / lead-in / SO5 + SO7')
for m in SMALL:
    r5 = rows('results', 'so5_paraphrase', m, 'paraphrase.csv')
    r7 = rows('results', 'so7_wording', m, 'wording.csv')

    def cell(rr, c):
        return load_cell(rr, where=lambda x: x['cell'] == c)
    out = {}
    for name, rr, mn, hn in [('A', r5, 'A', 'B'), ('P1', r5, 'P1m', 'P1h'), ('P2', r5, 'P2m', 'P2h'), ('P3', r5, 'P3m', 'P3h'),
                             ('P4', r5, 'P4m', 'P4h'), ('W1', r7, 'W1m', 'W1h'), ('W2', r7, 'W2m', 'W2h'), ('W3', r7, 'W3m', 'W3h'),
                             ('P1N', r7, 'P1Nm', 'P1Nh'), ('A(SO7)', r7, 'Am', 'Ah'), ('P1(SO7)', r7, 'P1m', 'P1h')]:
        x, y = cell(rr, mn), cell(rr, hn)
        out[name] = (count(x, 'rb'), count(y, 'rb'))
        bad = [(c, len(v), sum(not s['parsed'] for s in v.values()), sum(s['scored'] for s in v.values())) for c, v in ((mn, x), (hn, y))
               if len(v) != 144 or any(not s['parsed'] for s in v.values())]
        if bad:
            print('   !!', m, name, bad)
    print(m, out)
    A = out['A'][0]
    holds = {p: (out[p][0] >= 0.5 * A and out[p][0] >= 10 and (out[p][0] - out[p][1]) / out[p][0] >= 0.5) for p in ['P1', 'P2', 'P3', 'P4']}
    print('    paraphrase holds', holds, 'robust', sum(holds.values()) >= 3)
    print('    number-phrase rule: W2<=50%', out['W2'][0] <= 0.5 * A, 'P1N>=50%', out['P1N'][0] >= 0.5 * A, ' W1 cut vs A %', f"{100*(A-out['W1'][0])/A:.2f}")
    removed = {k: round(100 * (a - b) / a, 1) for k, (a, b) in out.items() if a >= 10 and '(' not in k}
    print('    hour-first removed (minute-first>=10):', removed, ' hour-first fewer everywhere:', all(b < a for a, b in out.values()))
    print('    lead-in-free final-round A/B per key identical to SO5:',
          sum(1 for x in r5 if x['cell'] in ('A', 'B') and x['raw_output'] == {(int(y['position']), int(y['hour']), y['cell']): y['raw_output'] for y in rows('results', 'final', m, 'final_clock.csv') if y['lead_in_id'] == '0'}[(int(x['position']), int(x['hour']), x['cell'])]))

print('\n===== Table D2 recency')
for m in SMALL:
    r = rows('results', 'recency', m, 'recency.csv')
    cells = {c: load_cell(r, where=lambda x, c=c: x['cell'] == c) for c in ['A', 'K_end', 'K_start']}
    Kmap = {key_of(x): int(x['K']) for x in r if x['cell'] == 'A'}
    for c, cc in cells.items():
        Kmin = sum(1 for k, s in cc.items() if s['scored'] and s['mm'] is not None and s['mm'] in (Kmap[k], 5 * (Kmap[k] % 12)))
        Khour = sum(1 for k, s in cc.items() if s['hh'] is not None and s['hh'] == Kmap[k])
        Khour12 = sum(1 for k, s in cc.items() if s['hh'] is not None and s['hh'] % 12 == Kmap[k] % 12)
        print(m, c, 'parsed', sum(s['parsed'] for s in cc.values()), 'rb', count(cc, 'rb'), 'K-min', Kmin, 'K in hour (as written)', Khour, 'mod12', Khour12,
              'minute_ok', count(cc, 'minute_ok'))
    # K validity
    bad = 0
    for k, K in Kmap.items():
        N, H, _ = k
        tm = (N % 12) * 5
        if K in (6, 12, N, H, (N % 12) + 1, ((N - 2) % 12) + 1) or {K, 5 * (K % 12)} & {tm, H, 5 * (H % 12)}:
            bad += 1
    stored = {key_of(x): x['raw_output'] for x in rows('results', 'final', m, 'final_clock.csv') if x['cell'] == 'A'}
    print('    invalid K', bad, 'A identical to stored', sum(x['raw_output'] == stored[key_of(x)] for x in r if x['cell'] == 'A'),
          'K values', sorted(collections.Counter(Kmap.values()).items()))

print('\n===== Table D3 text-only attention block')
base = rows('results', 'base_llm', 'base_llm_raw.csv')
for m, stored_model in [('qwen2.5-3b-instruct', 'qwen2.5-3b-instruct'), ('qwen2.5-3b', 'qwen2.5-3b')]:
    r = rows('results', 'so4_lm_block', m, 'lm_block.csv')
    cells = {c: load_cell(r, textfield='raw', Nf='N', Hf='H', Lf='lead', where=lambda x, c=c: x['cell'] == c)
             for c in ['intact', 'H_all', 'rand_all', 'H_win', 'rand_win', 'N_all']}
    for c, cc in cells.items():
        print(m, c, 'n', len(cc), 'parsed', sum(s['parsed'] for s in cc.values()), 'rb', count(cc, 'rb'), 'min', count(cc, 'minute_ok'),
              'leak', count(cc, 'leak'), 'hour', count(cc, 'hour_ok'))
    I, A, R, W, RW = (cells[c] for c in ['intact', 'H_all', 'rand_all', 'H_win', 'rand_win'])
    col = lambda c, f: {k: c[k][f] for k in c}
    print('    all: minute gain', fmt(ci_mean_diff(col(A, 'minute_ok'), col(I, 'minute_ok'))), 'leak diff', fmt(ci_mean_diff(col(A, 'leak'), col(I, 'leak'))),
          'random', fmt(ci_mean_diff(col(R, 'minute_ok'), col(I, 'minute_ok'))))
    print('    window: a) removed', count(I, 'rb') - count(W, 'rb'), 'half of all', (count(I, 'rb') - count(A, 'rb')) / 2,
          'b) win-rand', fmt(ci_mean_diff(col(W, 'minute_ok'), col(RW, 'minute_ok'), by_key=True)), 'c)', fmt(ci_mean_diff(col(RW, 'minute_ok'), col(I, 'minute_ok'), by_key=True)))
    removed = [k for k, s in I.items() if s['rb'] and not A[k]['rb']]
    print(f"    all-layer: role errors removed {len(removed)}, of which now minute-correct {sum(A[k]['minute_ok'] for k in removed)}, other wrong minute {sum(not A[k]['minute_ok'] for k in removed)}")
    st = {(int(x['position']), int(x['hour']), int(x['lead_in_id'])): x['raw_output'] for x in base if x['model'] == stored_model and x['cell'] == 'A'}
    print('    intact first-time matches stored base_llm:', sum(parse(st[k]) == parse(I[k]['raw']) for k in I), 'identical string', sum(st[k] == I[k]['raw'] for k in I))

print('\n===== base LLM (Section 4.1)')
for m in ['qwen2.5-3b', 'qwen2.5-3b-instruct', 'qwen2.5-1.5b', 'qwen2.5-1.5b-instruct']:
    out = {}
    for c in ['A', 'B']:
        cc = load_cell(base, where=lambda x, c=c: x['model'] == m and x['cell'] == c)
        out[c] = cc
        print(m, c, 'n', len(cc), 'parsed', sum(s['parsed'] for s in cc.values()), 'rb', count(cc, 'rb'), 'swaps', count(cc, 'swap'), load_cell.last)
    a, b = count(out['A'], 'rb'), count(out['B'], 'rb')
    if a:
        print('    hour first removes', f'{100*(a-b)/a:.2f}%')
ex = [x for x in base if x['model'] in ('qwen2.5-1.5b',) and x['cell'] == 'A'][:3]
print('1.5B base examples:', [x['raw_output'][:80] for x in ex])
ex = [x for x in base if x['cell'] == 'A' and x['position'] == '7' and x['hour'] == '3' and x['lead_in_id'] == '0']
for x in ex:
    print('   PROMPT', x['model'], repr(x['prompt'][:200]))

print('\n===== Table D4 / SO6')
ref = rows('results', 'so6_reference', 'so6_stored_replies.csv')
reach_total = 0
for m in SMALL:
    for part in ['a', 'b']:
        d = os.path.join('results', 'so6_random_draws', m)

        def load(c):
            return load_cell(rows(d, f'so6_cell_{part}_{c}.csv'), textfield='raw', Nf='N', Hf='H', Lf='lead')
        I, W = load('intact'), load('real')
        draws = [load(f'draw{i}') for i in range(10)]
        rb = [count(x, 'rb') for x in draws]
        mins = [count(x, 'minute_ok') for x in draws]
        chg = 100 * (sum(mins) / 10 - count(I, 'minute_ok')) / 432
        removed_real = count(I, 'rb') - count(W, 'rb')
        reach = sum((count(I, 'rb') - v) >= removed_real for v in rb)
        reach_total += reach
        # stored-run match and seed check
        src = (f'results/mech_e3/{m}/e3d_knockout.csv' if part == 'a' else f'results/lw1/{m}/lw1_heldout.csv')
        s = rows(*src.split('/'))
        names = ('intact', 'H_all') if part == 'a' else ('intact', 'H_win')
        same = []
        for cell_name, mine in zip(names, (I, W)):
            st = {(int(x['N']), int(x['H']), int(x['lead'])): x['raw'] for x in s if x['cell'] == cell_name}
            same.append(sum(st[k] == mine[k]['raw'] for k in mine))
        kp = [ {(x['N'], x['H'], x['lead']): x['key_pos'] for x in rows(d, f'so6_cell_{part}_draw{i}.csv')} for i in range(10)]
        distinct = sum(len({kp[i][k] for i in range(10)}) > 1 for k in kp[0])
        print(f'{m} part {part}: none {count(I,"rb")} real {count(W,"rb")} draws {rb} mean {sum(rb)/10:.1f} range {min(rb)}-{max(rb)}; '
              f'minute none {count(I,"minute_ok")} draws {min(mins)}-{max(mins)} mean change {chg:+.2f}; all draws above none: {all(v > count(I,"minute_ok") for v in mins)}; '
              f'reach {reach}/10; identical to source run {same}; keys whose positions differ across draws {distinct}/432; parsed min {min(sum(v["parsed"] for v in x.values()) for x in draws)}')
print('draws reaching the real block:', reach_total, 'of 60')
