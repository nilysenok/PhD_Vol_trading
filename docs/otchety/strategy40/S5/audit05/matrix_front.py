"""One coordinated diagnostic on two verified synthetic scores, no pressure on R."""
from fractions import Fraction as Q
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
S5=HERE.parent
TEMP=S5.parents[3]/'data/run/strategy40/S5'
MODE='study505_matrix_01'
SHA='562de7b532ccb72e2d17aab8e33af150561aa15e97ace264fadd977d312bd49d'
PINS={'author':'2d5d1b7db3c0c2deaa69c40826d7d2d0d4f13c28e9b5ed14f938431cd7b08f63',
      'independent':'d40e5625e9c45384fc84ea9d4f77c0578711c9c1c063307b1e71adb616dc356b'}
AXES=('sh','annual','dd','days')
DAY='N M MA OA A MB OB B L CP CH C'.split()
BOOKS=['REF118','E_REF',*DAY,*('E_'+k for k in DAY)]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path,pin):
    assert path.resolve(strict=True)==path and path.stat().st_nlink==1
    raw=path.read_bytes()
    assert digest(raw)==pin
    return raw


def exact(a,b):
    a,b=float(a),float(b)
    assert math.isfinite(a) and math.isfinite(b)
    d=Q(b)-Q(a)
    s=(b>a)-(b<a)
    assert (d>0)-(d<0)==s
    return str(d),s


def relations(frame):
    assert list(frame.index)==BOOKS
    result={}
    for a in BOOKS[1:]:
        above=[]
        for b in BOOKS[1:]:
            if a==b or a.startswith('E_')!=b.startswith('E_'):
                continue
            assert frame.at[a,'family']==frame.at[b,'family']==('day' if a in DAY else 'combined')
            data=[exact(frame.at[a,k],frame.at[b,k]) for k in AXES]
            diffs,signs=map(list,zip(*data))
            edge=min(signs)>=0 and max(signs)>0
            if edge:
                above.append(b)
            result[a,b]=dict(diff=diffs,signs=signs,edge=edge)
        assert ','.join(above)==frame.at[a,'superior'] and len(above)==frame.at[a,'dominated']
    assert len(result)==288
    return result


def compare(x,y):
    assert list(x)==list(y) and x.index.equals(y.index)
    fields=[]
    for a in x.index:
        for k in x:
            u,v=x.at[a,k],y.at[a,k]
            if pd.isna(u) and pd.isna(v) or u==v:
                continue
            if k=='superior':
                fields.append(dict(book=a,field=k,before=u,after=v))
                continue
            d,s=exact(u,v)
            fields.append(dict(book=a,field=k,before=str(Q(float(u))),after=str(Q(float(v))),delta=d,sign=s))
    left,right=map(relations,(x,y))
    pairs=[]
    for key,v in left.items():
        w=right[key]
        changed=[k for k,x1,x2 in zip(AXES,v['signs'],w['signs']) if x1!=x2]
        pairs.append(dict(a=key[0],b=key[1],author=v,independent=w,axes=changed,
                          changed=v['edge']!=w['edge']))
    return fields,pairs


def run():
    log=HERE/'front01.jsonl'
    with log.open('x') as out:
        def mark(status,**data):
            print(json.dumps(dict(event=status,calls=0,**data),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        mark('START',sha=SHA,source=digest(Path(__file__).read_bytes()),scores=PINS)
        try:
            path=S5/'study05'/(MODE+'.jsonl')
            events=list(map(json.loads,read(path,SHA).splitlines()))
            assert events[0]['mode']=='matrix' and events[-1]['event']=='ERROR' and all(q['calls']==0 for q in events)
            pins={q['role']:q['files']['scores']['sha256'] for q in events if q['event']=='PUBLISHED'}
            assert pins==PINS
            frames=[]
            for name,pin in PINS.items():
                frames.append(pd.read_parquet(io.BytesIO(read(TEMP/MODE/name/'scores.parquet',pin))).set_index('book'))
            fields,pairs=compare(*frames)
            for i in range(0,len(fields),16):
                mark('FIELDS',changes=fields[i:i+16])
            for i in range(0,288,16):
                mark('PAIRS',items=pairs[i:i+16])
            affected=[(q['a'],q['b'],q['axes'],q['changed']) for q in pairs if q['axes'] or q['changed']]
            assert affected and read(path,SHA)
            mark('SUCCESS',pairs=len(pairs),fields=len(fields),affected=affected)
            print(affected)
        except BaseException as e:
            mark('ERROR',reason=repr(e))
            raise
    print(digest(log.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run()
