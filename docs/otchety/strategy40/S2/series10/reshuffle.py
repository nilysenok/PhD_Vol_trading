"""One announced interval at a time, before the effective date."""
from math import log,isfinite
import numpy as np
from book import Scenario
from series06.rules267 import moves
from series07.at_open import mixed
from series07.orders import install
from .rules430 import FAMILY
from .rules431 import source,normal
from .screen import opportunity

BANDS=('unknown','effective','empty','cleaned','add','remove','more','less','both')
POSITIONS=('ALUPHX','BMVQJY','CNWRKZ')


def external(line):
    code=''.join(c for c in line.casefold() if c.isalpha())
    return not any(x in code for x in ('мечел','лср','mechel','lsr'))


def seasonal(day):
    return day.month%3==0 and day.day<=21


def clock(days,view,lag):
    bands=[]
    notices={}
    raw=np.zeros((len(days),5),dtype=int)
    for i,d in enumerate(days):
        label='unknown'
        if i>=lag and days[i-lag].year>=2015:
            at=days[i-lag]
            msgs=view(at)
            assert all(p<at and p<e for p,e,_,_ in msgs)
            assert len(msgs)==len({p for p,_,_,_ in msgs})==len({(e.year,(e.month-1)//3) for _,e,_,_ in msgs})
            active=[row for row in msgs if row[1]>=d]
            if active:
                (p,e,up,down),=active
                if e==d:
                    label='effective'
                else:
                    a,r=sum(map(external,up)),sum(map(external,down))
                    label=('empty' if not up and not down else 'cleaned' if a+r==0 else 'add' if r==0
                           else 'remove' if a==0 else 'more' if a>r else 'less' if r>a else 'both')
                    issue=notices[d]=p.toordinal()
                    q=(e.year-2015)*4+(e.month-1)//3+1
                    assert 1<=q<=28
                    raw[i]=(issue,a,r,(e-d).days,q)
        bands.append(label)
    return np.array(bands),notices,raw


def obtain(p,view):
    p.band,p.notice,p.reg={},{},{}
    for lag in (0,1):
        p.band[lag],p.notice[lag],p.reg[lag]=clock(p.calendar.date,view,lag)


def match(band,slot):
    return np.isin(band,(('add','more'),('remove','less'),('more','less','both'))[slot])


def situation(p,src):
    z=moves(p,np.array([42]))[:,:,0]
    p.info={}
    for i,j in zip(*np.where(src.signal)):
        prices=z[i,np.isfinite(z[i])]
        n=len(prices)
        negative=int((np.round(prices,10)<0.).sum())
        middle=float(np.median(prices))
        group=next(([v for v in ids if v!=j] for ids in FAMILY if j in ids),[])
        peers=np.median(z[i,group]) if group else np.nan
        group_known=isfinite(peers)
        broad=n>=12 and negative>=9
        strong=broad and round(middle,10)<=-.0014
        weak=n>=12 and group_known and round(float(peers),10)<0 and round(float(z[i,j]-peers),10)<=-.0014
        m=log(p.market[i,44,3]/p.market[i,42,0])
        base=(z[i,j],n,negative,middle,float(peers) if group_known else 0.,float(not group_known),
              m if isfinite(m) else 0.,float(not isfinite(m)))
        p.info[i,j]=base+(broad,strong,weak)


def permission(p,k,i):
    if k in 'TF':
        return False
    if k in 'UVW':
        return True
    if k in 'PQR':
        return seasonal(p.calendar[i])
    label=p.band[int(k in 'LMN')][i]
    if k in 'HJK':
        return label in BANDS[2:4]
    if k in 'XYZ':
        return label in BANDS[2:]
    slot=next(h for h,group in enumerate(POSITIONS) if k in group)
    return bool(match(label,slot))


def early(p,key,i,j,opening,q,cfg):
    p.quick=51
    return key in POSITIONS[2] and permission(p,key,i)


def choices(p,src,keys):
    situation(p,src)
    p.early,p.execute=early,normal
    filters={k:src.signal.copy() for k in keys}
    for (i,j),facts in p.info.items():
        broad,strong,weak=facts[-3:]
        for k in keys:
            take=broad or k=='F'
            if k in POSITIONS[0] and strong and permission(p,k,i):
                take=False
            if k in POSITIONS[1] and weak and permission(p,k,i):
                take=True
            filters[k][i,j]=take
    return install(p,src,dict.fromkeys(keys,45),filters)


def prepare(p):
    book=mixed(p,choices(p,source(p),'F'),Scenario(),[('F',)])['F']
    panels={0:[],1:[]}
    for row in book:
        i,j=p.first+int(row['day']),row['j']
        d=p.calendar[i].date()
        cal=(*(d.weekday()==w for w in range(5)),d.day,d.month,seasonal(d))
        for lag,out in panels.items():
            stamp,a,r,remaining,q=p.reg[lag][i]
            x=tuple(map(float,(*p.info[i,j],*cal,remaining,stamp>0)))
            z=(float(a+r>0),float(a),float(r))
            out.append(opportunity(p,row,x,z))
    return book,panels
