"""Step 1: rows, duplicate keys, empty replies, parse failures, and stored prompts against Table A1 / Appendix D."""
import os, sys, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403
csv.field_size_limit(10**9)

LEADS = ['', 'Consider a standard 12-hour analog clock.', 'Here is a question about reading a clock.']
Q = ' What time does the clock show? Answer only in HH:MM format.'


def M(n):
    return (n % 12) * 5


long_ = 'The long minute hand is pointing at {m}, and the short hour hand is pointing at {h}.'
rev_ = 'The short hour hand is pointing at {h}, and the long minute hand is pointing at {m}.'
W = {  # Table A1
    'A': lambda n, h: long_.format(m=f'the number {n}', h=f'the number {h}'),
    'B': lambda n, h: rev_.format(m=f'the number {n}', h=f'the number {h}'),
    'Cp': lambda n, h: long_.format(m=f'minute {M(n)}', h=f'the number {h}'),
    'Dp': lambda n, h: rev_.format(m=f'minute {M(n)}', h=f'the number {h}'),
    'E': lambda n, h: long_.format(m=f'minute {n}', h=f'the number {h}'),
    'F': lambda n, h: rev_.format(m=f'minute {n}', h=f'the number {h}'),
    'App': lambda n, h: long_.format(m=f'the number {n}', h=f'hour {h}'),
    'Bpp': lambda n, h: rev_.format(m=f'the number {n}', h=f'hour {h}'),
}
NUM = 'zero one two three four five six seven eight nine ten eleven twelve'.split()


def check_prompts(label, table, cellf, nf, hf, leadf, pf, templates, strip_prefix=None):
    bad = []
    n = 0
    for a in table:
        c = cellf(a)
        if c not in templates:
            continue
        N, H = int(a[nf]), int(a[hf])
        body = templates[c](N, H)
        lead = leadf(a)
        exp = (lead + ' ' if lead else '') + body + Q
        n += 1
        if a[pf] != exp:
            bad.append((c, N, H, a[pf], exp))
    print(f'    prompts {label}: {n} checked, {len(bad)} differ from the paper wording' + (f'; e.g. {bad[0][0]} stored={bad[0][3]!r} paper={bad[0][4]!r}' if bad else ''))


def basic(path, keycols, rawcol):
    r = list(csv.DictReader(open(path, encoding='utf-8')))
    keys = collections.Counter(tuple(a[k] for k in keycols) for a in r)
    dup = sum(v - 1 for v in keys.values() if v > 1)
    empty = sum(1 for a in r if not a[rawcol].strip())
    return r, len(r), dup, empty


groups = collections.defaultdict(list)


def report(pattern, keycols, rawcol, per_cell_keys=None, parse_time=True):
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        rel = os.path.relpath(f, ROOT).replace('\\', '/')
        r, n, dup, empty = basic(f, keycols, rawcol)
        bycell = collections.Counter(a.get('cell', a.get('condition', '')) for a in r)
        unp = collections.Counter(a.get('cell', a.get('condition', '')) for a in r if parse_time and not parse(a[rawcol].replace('**', '')))
        flag = ''
        if per_cell_keys:
            short = {c: v for c, v in bycell.items() if v != per_cell_keys}
            if short:
                flag = f' CELLS NOT {per_cell_keys}: {short}'
        print(f'  {rel}: rows {n}, dup {dup}, empty {empty}, unparsed {dict(unp) if unp else 0}{flag}')
        yield rel, r


L = lambda a: LEADS[int(a['lead_in_id'])] if a['lead_in_id'].isdigit() else a['lead_in_id']
print('== final round, look-alike, WD1')
for pat in ['results/final/*/final_clock.csv', 'results/lookalike/*/lookalike.csv', 'results/wd1/*/wd1.csv']:
    for rel, r in report(pat, ['cell', 'lead_in_id', 'position', 'hour'], 'raw_output', 432):
        check_prompts(rel, r, lambda a: a['cell'], 'position', 'hour', L, 'prompt', W)
print('== slot order (first run, JSON run)')
for pat in ['results/slot_order/*/slot_order.csv', 'results/slot_order_json/*/slot_order_json.csv']:
    for rel, r in report(pat, ['cell', 'lead_in_id', 'position', 'hour'], 'raw_output', 432, parse_time=False):
        x = [a for a in r if a['cell'] == 'A']
        check_prompts(rel + ' [cell A]', x, lambda a: a['cell'], 'position', 'hour', L, 'prompt', W)
        for c in sorted({a['cell'] for a in r} - {'A'}):
            p = next(a['prompt'] for a in r if a['cell'] == c)
            print(f'      {c}: {p!r}')
print('== conversion_test text_only')
for rel, r in report('results/*/conversion_test.csv', ['condition', 'lead_in_id', 'position', 'hour'], 'raw_output', 432):
    x = [dict(a, cell='A') for a in r if a['condition'] == 'text_only']
    check_prompts(rel + ' [text_only]', x, lambda a: a['cell'], 'position', 'hour', L, 'prompt', W)
print('== recency')
for rel, r in report('results/recency/*/recency.csv', ['cell', 'lead_in_id', 'position', 'hour'], 'raw_output', 432):
    for c in sorted({a['cell'] for a in r}):
        a = next(a for a in r if a['cell'] == c)
        print(f'      {c} (N={a["position"]}, H={a["hour"]}, K={a["K"]}): {a["prompt"]!r}')
print('== paraphrases and wording (Table D1)')
sent = {}
for pat in ['results/so5_paraphrase/*/paraphrase.csv', 'results/so7_wording/*/wording.csv']:
    for rel, r in report(pat, ['cell', 'lead_in_id', 'position', 'hour'], 'raw_output', 144):
        print('      lead ids', sorted({a['lead_in_id'] for a in r}))
        for c in sorted({a['cell'] for a in r}):
            p = next(a['prompt'] for a in r if a['cell'] == c and a['position'] == '7' and a['hour'] == '3')
            sent.setdefault(c, set()).add(p.replace(Q, ''))
for c in sorted(sent):
    print('   ', c, sent[c])
print('== base LLM')
for rel, r in report('results/base_llm/base_llm_raw.csv', ['model_id', 'cell', 'lead_in_id', 'position', 'hour'], 'raw_output'):
    check_prompts(rel, r, lambda a: a['cell'], 'position', 'hour', L, 'prompt', W)
    print('     rows per model/cell', collections.Counter((a['model_id'], a['cell']) for a in r))
print('== money, eggs, battery, order flip')
for pat, k, pt in [('results/final/*/final_money.csv', ['cell', 'u', 'v'], False), ('results/final/*/final_eggs.csv', ['cell', 'u', 'v'], False),
                   ('results/battery/*/battery_text.csv', ['task', 'condition', 'order', 'u', 'v'], False), ('results/order_generality/*/order_flip.csv', ['order', 'lead_in_id', 'position', 'hour'], True),
                   ('results/order_generality/*/date_task.csv', ['order', 'month', 'day'], False)]:
    for rel, r in report(pat, k, 'raw_output', parse_time=pt):
        pass
print('== image runs')
for pat in ['results/*/results.csv', 'results/*/describe.csv', 'results/final/*/describe_hourfirst.csv']:
    for rel, r in report(pat, ['filename'], 'raw_answer'):
        pass
