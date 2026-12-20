"""Saved per-bar charges, checked against closed and marked campaign results."""
from fractions import Fraction as Q
import hashlib
import numpy as np
import pandas as pd
from source_s606 import require
from duration_s606 import calendar


def accumulated(charges,role):
    """Sum the same binary charges, independently of any earlier campaign."""
    if role=="author":
        fresh=0.
        ratios=[]
        for amount in charges:
            fresh+=float(amount)
            ratios.append(float(amount).as_integer_ratio())
        scale=max(d for n,d in ratios)
        exact=Q(sum(n*(scale//d) for n,d in ratios),scale)
    else:
        require(role=="independent","role")
        fresh=float(np.add.accumulate(np.r_[0.,charges])[-1])
        exact=sum((Q.from_float(float(z)) for z in charges),Q())
    return fresh,exact


def payments(b,role):
    o=b.open.to_numpy()
    c=b.close.to_numpy()
    x=b.position.to_numpy()
    v=b["div"].to_numpy()
    if role=="author":
        prior=np.r_[0.,x[:-1]]
        cash=prior*np.log(o/np.r_[o[0],c[:-1]])
        cash+=prior*.87*v
        cash+=x*np.log(c/o)
        cash-=abs(x-prior)*.0005
        balance=np.cumsum(cash)
    else:
        prev=np.roll(c,1)
        prev[0]=o[0]
        prior=np.roll(x,1)
        prior[0]=0.
        cash=np.log(o/prev)*prior
        cash+=(.87*prior)*v
        cash+=np.log(c/o)*x
        cash-=.0005*np.abs(x-prior)
        balance=np.empty_like(cash)
        total=0.
        for j in range(len(cash)):
            total+=float(cash[j])
            balance[j]=total
    require(np.isfinite(balance).all() and set(np.unique(x))<={0.,1.},"charges")
    return cash,balance,np.flatnonzero(x>prior),np.flatnonzero(x<prior)


def campaigns(p,source,rank,role,holds):
    dates=calendar({p:source},role)
    known=holds.loc[holds.path==p].reset_index(drop=True)
    pd.testing.assert_frame_equal(known,dates,check_exact=True,check_dtype=False)
    keyed={(r.ticker,r.vhod):r for r in rank.itertuples() if r.part!="R"}
    trades={(t.ticker,t.vhod):t for t in source["trades"].itertuples()}
    require(len(trades)==len(dates)==len(keyed)==len(rank)//2,"campaign size")
    end=pd.Timestamp("2019-01-01")
    out=[]
    for ticker,b in source["positions"].groupby("ticker"):
        clock=pd.DatetimeIndex(b.vremya)
        cash,balance,buys,sales=payments(b,role)
        edge=clock.searchsorted(end)
        require(len(buys)-len(sales) in (0,1),"pairing")
        for idx,start in enumerate(buys):
            entry=clock[start]
            row=keyed.pop((ticker,entry))
            t=trades.pop((ticker,entry))
            marked=idx>=len(sales)
            stop=len(clock)-1 if marked else sales[idx]
            require(start<=stop and ((marked and pd.isna(t.vyhod)) or
                    (not marked and t.vyhod==clock[stop])),"sale")
            whole=float(balance[stop])-(float(balance[start-1]) if start else 0.)
            require(whole.hex()==float(t.rezultat).hex(),"original accumulation")
            crosses=start<edge<=stop
            last=edge-1 if crosses else stop
            require(clock[last].normalize()<=row.day and (crosses or row.day==clock[last].normalize()) and
                    (not crosses or row.day<end) and bool(row.mark)==(crosses or marked),"edge")
            if not crosses:
                require(float(row.value).hex()==whole.hex() and row.carry==0,"uncut")
            cut=cash[start:last+1]
            fresh,exact=accumulated(cut,role)
            require(abs(fresh-row.value)<2.e-12 and abs(float(exact)-row.value)<2.e-12 and
                    abs(row.value+row.carry-whole)<2.e-12,"reconciliation")
            proof=hashlib.sha256(cut.tobytes()).hexdigest()
            out.append((p,row.part,ticker,entry,clock[stop],marked,crosses,
                        float(row.value),fresh,str(exact),float(row.carry),proof))
    require(not keyed and not trades,"missing movement")
    fields="path part ticker entry last mark crosses original fresh exact carry proof".split()
    return pd.DataFrame(out,columns=fields)


def combine(rows):
    by_key=["path","ticker","entry"]
    data=pd.concat([x for x in rows if len(x)] or rows[:1],ignore_index=True)
    require(not data.duplicated(by_key).any(),"duplicate campaign")
    if len(data):
        ids=["ticker","entry","last","mark"]
        counts=data.groupby(ids)[["proof","exact","fresh"]].nunique()
        require((counts==1).all().all(),"nonidentical cash flows")
    return data.sort_values(by_key).reset_index(drop=True)
