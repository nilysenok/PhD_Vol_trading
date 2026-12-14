"""Only published C129_CLOCK summaries."""
import json
import math
from retro_books import HERE,check,sha,read,TOL
from clock129_author import IDS,TAGS


def published(side):
    p = HERE.parent/f'state/clock129_{side}.json'
    events = list(map(json.loads,p.with_suffix('.jsonl').read_text().splitlines()))
    check([v['status'] for v in events]==['START','SUCCESS'] and
          sha(p)==events[1]['sha256'],'publication')
    return read(p)['groups'],sha(p)


def compare():
    a,ha = published('author')
    b,hb = published('check')
    expected = {f'{k}/{r}/{t}' for k in IDS for r in ('R1','R2') for t in TAGS}
    check(expected==a.keys()==b.keys(),'keys')
    errors = []
    for k in sorted(expected):
        x,y = a[k],b[k]
        check(len(x)==len(y)==15 and x[:5]==y[:5],k+' counts')
        for v,w in zip(x[5:],y[5:]):
            check(math.isfinite(v-w) and abs(v-w)<=TOL,k+' amounts')
            errors.append(abs(v-w))
    return dict(author=ha,independent=hb,counts=5*len(a),amounts=len(errors),max_delta=max(errors))


if __name__=='__main__':
    print(compare())
