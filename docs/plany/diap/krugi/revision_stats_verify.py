"""Only sealed D-212 outputs. Validate the complete fixed family before reporting."""
import hashlib
import json
from pathlib import Path
import math

STATE = Path(__file__).resolve().parents[1]/'state'


def load(role):
    d = STATE/f'revision_stats_{role}_01'
    log = list(map(json.loads,(d/'journal.jsonl').read_text().splitlines()))
    raw = (d/'result.json').read_bytes()
    if [r['status'] for r in log if r['status'] not in ('KEY','EVALUATED')]!=['START','SUCCESS']:
        raise ValueError('journal')
    if hashlib.sha256(raw).hexdigest()!=log[-1]['sha256']:
        raise ValueError('SHA')
    return json.loads(raw)


def walk(a,b,p=''):
    if type(a)!=type(b):
        raise ValueError((p,type(a),type(b)))
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError((p,a.keys()^b.keys()))
        for k in a:
            yield from walk(a[k],b[k],p+'/'+k)
    elif isinstance(a,list):
        if len(a)!=len(b):
            raise ValueError(p)
        for i,v in enumerate(a):
            yield from walk(v,b[i],p+'/'+str(i))
    elif isinstance(a,float):
        if not math.isclose(a,b,abs_tol=2e-12,rel_tol=0.) or (a>0)-(a<0)!=(b>0)-(b<0):
            raise ValueError((p,a,b))
        yield abs(a-b)
    elif a!=b:
        raise ValueError((p,a,b))
    else:
        yield 0.


def verified():
    a,b = load('author'),load('check')
    delta = list(walk(a,b))
    print(len(delta),max(delta))
    return a


if __name__=='__main__':
    data = verified()
    print(data['differences'])
    for side in 'AB':
        for name,g in data[side]['grids'].items():
            print(side,name,{v:min(r[v] for r in g['rows'].values()) for v in ('n','nmax','holm','bonf_N')})
