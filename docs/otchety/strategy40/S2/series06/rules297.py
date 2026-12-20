"""One opportunity per reservation with at most one new actual purchase inside it."""
from dataclasses import replace
import numpy as np
from series04.rules180 import scale,normalized
from .rules260 import broad,high,FILES as OLD
from .rules267 import detail as ordinary
from .rules271 import rules as afternoon
from .rules292 import sources,merge,build,contrast,coverage,VARIABLE
from .rules294 import repeat,prepare,GROUPS,PAIRS,FILES as MORE
FILES=(*OLD,*MORE,'rules271.py','rules294.py','rules260.py')


def schedule(p,m,s,late,again):
    assert not (s&~m).any()
    i,j=np.indices(m.shape)
    d=i-p.first
    valid=(d>=0)&(i+4<len(m))
    n=d+7*j
    first=merge(p,m,late)
    codes,due,parent={},{},{}
    for k in GROUPS[0]:
        if k in 'VW':
            period=140 if k=='V' else 90
            x=4*(valid&(n%period==0))
            short=n//period%3==0
        else:
            x=m.astype(int) if k in 'AD' else first.copy()
            short=((x==1)&~s)|(k in 'DTU')
        end=np.where((x>0)&short,62,224)
        origin=np.where(x>0,d,-1)
        if k in 'CU':
            for t,h in zip(*np.where((x==1)&~s)):
                for r in (t+2,t+3):
                    if again[r,h]:
                        assert x[r,h]==0
                        x[r,h]=3
                        origin[r,h]=t-p.first
                        end[r,h]=62 if k=='U' else 54*(t+4-r)+8
                        break
        codes[k],due[k],parent[k]=x,end,origin
    slot=np.where((n%90==0)&(n//90%2==1),43,2)
    assert (slot[codes['V']>0]==2).all()
    return codes,due,parent,slot


def rules(p):
    src=sources(p)
    m=src[1][0].signal
    s=broad(p)['A'].accept|high(p)['B'].accept
    late=afternoon(p)['A']
    src[2]=late,p.entries['A']
    again,_=repeat(p,src)
    codes,due,p.episode,slot=schedule(p,m,s,late.accept,again)
    blank=np.full(m.shape,np.nan)
    src[4]=replace(src[1][0],reference=blank,shock=blank,scale=blank),slot
    out=build(p,src,codes,due)
    p.extra_fields.extend([('episode','i4'),('effective','i1')])
    p.adjust,p.prepare=True,prepare
    return out


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        ref=dict(A='D',B='T',C='U').get(k,'D')
        y=b[ref]
        v=extra[k]=ordinary(p,{k:x,'D':y},{k:arr[k],'D':arr[ref]},cfg)[k]
        valid=x['q']>0
        masks=(x['day']<p.split,x['day']>=p.split)
        v.update(counts=[(valid&(x['origin']==h)).sum() for h in range(1,5)],
                 pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,5)],
                 repeats=[(valid&(x['origin']==3)&mask).sum() for mask in masks])
        if k in 'ABC':
            for field in ('day','j','buy','q','debit','origin','effective','episode'):
                assert np.array_equal(x[field],y[field])
            assert np.array_equal(x['o'][valid],y['o'][valid])
            v.update(changes=[(valid&(x['sell']!=y['sell'])&mask).sum() for mask in masks],
                     regular=normalized(scale(p,x),scale(p,b['V' if k=='A' else 'W'])))
            if k!='A':
                prior='A' if k=='B' else 'B'
                v.update(previous=contrast(p,x,b[prior]),
                         delta=[a.sum()/100 for a in np.split(arr[k]['net']-arr[prior]['net'],[p.split])])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(regular=min(t['regular'])>0,previous=k=='A' or min(t['delta'])>0,
                goals=all(s['base']['tests'][k]['goals']),
                robust=all(min(s[h]['extra'][k][label])>0 for h in ('base','b7','late','joint','b12')
                           for label in ('cut','delta_cut')))


def power(k,s):
    v=s['extra'][k]
    return coverage(s,'DTUVW') and min(v['changes'])>=10 and (k!='C' or min(v['repeats'])>=20)
