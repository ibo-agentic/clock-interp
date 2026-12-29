"""Section 4.4 (other two-number tasks, money/eggs, image role errors) and the order-flip run."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403

SMALL = ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']
M5 = SMALL + ['qwen2.5-vl-7b', 'internvl3-8b']
clean = lambda t: re.sub(r'\*+|`+|_{2,}|~~', '', t or '')


def two(task, text):
    t = clean(text)
    pat = {'date': r'(\d{1,2})\s*/\s*(\d{1,2})', 'coords': r'\(\s*(\d{1,2})\s*,\s*(\d{1,2})\s*\)', 'score': r'(\d{1,2})\s*[-–—]\s*(\d{1,2})'}[task]
    m = re.search(pat, t)
    if m:
        return int(m.group(1)), int(m.group(2))
    if task == 'coords':
        n = re.findall(r'\d+', t)
        if len(n) >= 2:
            return int(n[0]), int(n[1])
    return None


print('== battery, text only (both orders pooled)')
for m in SMALL + ['qwen2.5-vl-7b', 'internvl3-8b', 'gemma-3-12b-it']:
    r = rows('results', 'battery', m, 'battery_text.csv')
    for task in ['date', 'coords', 'score']:
        x = [a for a in r if a['task'] == task and a['condition'] == 'text']
        c = collections.Counter()
        for a in x:
            u, v = int(a['u']), int(a['v'])
            p = two(task, a['raw_output'])
            if p is None:
                c['unparsed'] += 1
                continue
            if p == (u, v):
                c['correct'] += 1
            elif u != v and p == (v, u):
                c['swap'] += 1
            elif u != v and p in ((u, u), (v, v)):
                c['copy'] += 1
            else:
                c['other'] += 1
        print(f'  {m:16s} {task:6s} n={len(x)} correct {100*c["correct"]/len(x):.2f}% swaps {c["swap"]} copies {c["copy"]} unparsed {c["unparsed"]}')

print('\n== order_generality date task (23rd entry)')
for m in SMALL + ['qwen2.5-vl-7b']:
    r = rows('results', 'order_generality', m, 'date_task.csv')
    sw = sum(1 for a in r if int(a['month']) != int(a['day']) and two('date', a['raw_output']) == (int(a['day']), int(a['month'])))
    print(' ', m, 'swaps', sw, 'of', sum(int(a['month']) != int(a['day']) for a in r))

print('\n== order flip (23rd entry), own labels: S = hour slot N & minute 5H; RB = minute 5H and not truth')
for m in SMALL + ['qwen2.5-vl-7b']:
    r = rows('results', 'order_generality', m, 'order_flip.csv')
    res = {}
    for o in sorted({a['order'] for a in r}):
        c = load_cell(r, where=lambda a, o=o: a['order'] == o)
        S = sum(1 for k, s in c.items() if k[0] != k[1] and s['mm'] == 5 * (k[1] % 12) and s['hh'] % 12 == k[0] % 12)
        res[o] = (S, count(c, 'leak'), count(c, 'rb'))
    print(' ', m, '(S, RB_log, RB_paper)', res)

print('\n== money / eggs (29th entry, part 2)')


def money_val(t):
    m = re.search(r'\$?\s*(\d{1,3})\.(\d{2})', clean(t))
    return (int(m.group(1)), int(m.group(2))) if m else None


def eggs_val(t):
    m = re.search(r'(\d{1,2})\s*[-–]\s*(\d{1,3})', clean(t))
    return (int(m.group(1)), int(m.group(2))) if m else None


for m, task in [('internvl3-2b', 'money'), ('gemma-3-4b-it', 'eggs'), ('qwen2.5-vl-7b', 'eggs')]:
    r = rows('results', 'final', m, f'final_{task}.csv')
    for cell in ['RC', 'RN', 'IC', 'IN']:
        x = [a for a in r if a['cell'] == cell]
        conv = 5 if task == 'money' else 12
        rb = n = parsed = 0
        for a in x:
            u, v = int(a['u']), int(a['v'])
            # money keys: (u=D, v=N); eggs keys: (u=B, v=K)
            s2 = conv * v
            amb = u == v or u == s2
            p = (money_val if task == 'money' else eggs_val)(a['raw_output'])
            parsed += p is not None
            if amb:
                continue
            n += 1
            if p is not None and p != (u, s2) and p[1] in (u, conv * u):
                rb += 1
        print(f'  {m} {task} {cell}: n {len(x)} parsed {100*parsed/len(x):.1f}% non-ambiguous {n} RB {rb}   prompt: {x[0]["prompt"][:70]!r} u={x[0]["u"]} v={x[0]["v"]}')

print('\n== describe-then-answer on images: final role errors, minute-first vs hour-first (480 clocks)')


def img_rb(a, tol=None):
    th, tm = int(a['true_hour']), int(a['true_minute'])
    H = 12 if th % 12 == 0 else th % 12
    N = 12 if tm == 0 else tm // 5
    p = parse(clean(a['raw_answer']))
    if H == N or H == 5 * N or p is None:
        return False
    hh, mm = p
    whole = hh % 12 == H % 12 and mm == tm
    return (not whole) and mm in (5 * (H % 12), H), hh % 12 == N % 12


for m in SMALL:
    old = rows('results', m, 'describe.csv')
    new = rows('results', 'final', m, 'describe_hourfirst.csv')
    for name, d in [('minute-first', old), ('hour-first', new)]:
        rb = [img_rb(a) for a in d]
        cnt = sum(1 for x in rb if x and x[0])
        print(f'  {m} {name}: n {len(d)} RB {cnt}')
