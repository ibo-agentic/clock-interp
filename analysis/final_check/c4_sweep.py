"""Window-size sweep (Figure 3 and Section 4.3 text), recomputed from reply files."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401,F403

for m in ['qwen2.5-vl-3b', 'internvl3-2b', 'gemma-3-4b-it']:
    d = os.path.join('results', 'window_sweep', m)
    print(f'\n##### {m}')
    for split, fn in [('disc', 'sweep_discovery_replies.csv'), ('held', 'sweep_heldout_replies.csv')]:
        r = rows(d, fn)
        groups = collections.OrderedDict()
        for x in r:
            groups.setdefault((x['cell'], int(x['start']), int(x['end'])), []).append(x)
        out = {}
        for g, xs in groups.items():
            c = load_cell(xs, textfield='raw', Nf='N', Hf='H', Lf='lead')
            out[g] = (count(c, 'rb'), count(c, 'minute_ok'), len(c), load_cell.last['dups'], sum(not s['parsed'] for s in c.values()))
        if split == 'disc':
            disc = out
            print('  discovery cells', len(out), 'sizes', sorted({v[2] for v in out.values()}))
            bys = collections.defaultdict(dict)
            for (cell, s, e), v in out.items():
                bys[(cell, e - s)][s] = v[0]
            for k in sorted(bys, key=lambda t: (t[0], t[1])):
                if k[0] not in ('H_win',):
                    print('   ', k, bys[k])
                    continue
                best = min(sorted(bys[k]), key=lambda s: (bys[k][s], s))
                print(f'    size {k[1]}: starts {dict(sorted(bys[k].items()))} -> pick {best} ({bys[k][best]})')
        else:
            base = [v for (cell, s, e), v in out.items() if cell == 'intact']
            print('  held cells', {f'{c}[{s},{e})': v[:2] for (c, s, e), v in out.items()})
            b = base[0]
            for (cell, s, e), v in out.items():
                if cell != 'intact':
                    print(f'    {cell:9s} k={e-s} start {s}: share removed {100*(b[0]-v[0])/b[0]:+.2f}%  (RB {v[0]}/{b[0]}), dups {v[3]} unparsed {v[4]}')
