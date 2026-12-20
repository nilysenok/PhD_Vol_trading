"""Non-overlapping two-day blocks and ex-post K16 receivables."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from k12dev import NAMES,past
from book import Rule,shock,cents
from rules65 import read

PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABD')]


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,42]
    valid=p.present[:,:,1:43].sum(2)>=38
    x,s,e=shock(ref,np.where(valid,c,np.nan))
    e &= ((np.arange(len(c))[:,None]-p.first)%2==0)
    e[-1]=False
    q=np.sqrt(ref*c)
    m=np.abs(np.log(p.market[:,49,3]/p.market[:,1,0]))[:,None]
    quiet=m<past(m,20,40)
    p.hold=(p.close[:,:,49]<q)&e
    p.calm=p.hold & quiet
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),c,43,50)
    delayed=np.roll(e,1,axis=0)
    delayed[0]=False
    yes=delayed & np.roll(p.close[:,:,53]<q,1,axis=0)
    return dict(A=replace(d,exit='hold'), B=replace(d,exit='calm'), D=d,
                C=Rule(np.roll(ref,1,axis=0),np.roll(x,1,axis=0),np.roll(s,1,axis=0),
                       delayed,yes,d.target,np.roll(c,1,axis=0),2,8))


def detail(p,books):
    flags={}
    for r in read().itertuples():
        i=p.calendar.searchsorted(r.last_cum_date,side='right')
        key=i,NAMES.index(r.ticker)
        flags[key]=flags.get(key,Decimal(0))+Decimal(str(r.dps_rub))
    out={}
    for k in 'AB':
        b=books[k]
        legs=b[b['sell']>=54]
        div=gap=issues=0
        for row in legs:
            i,j,q=int(row['day'])+p.first+1,int(row['j']),int(row['q'])
            first=p.open[i,j,p.present[i,j].argmax()]
            div+=cents(flags.get((i,j),Decimal(0))*q)
            gap+=cents((Decimal(str(first))-Decimal(str(row['mark'])))*q)
            issues+=int(q%p.daily[i,j]!=0)
        dates=np.unique(legs['day'])
        out[k]=dict(dates=len(dates),halves=[(dates<p.split).sum(),(dates>=p.split).sum()],
                    count=len(legs),claim=div/100,overnight=gap/100,issues=issues,
                    with_claim=(b['net'].sum()+div)/100)
    return out
