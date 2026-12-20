"""Saved per-bar charges, checked against closed and marked campaign results."""
from fractions import Fraction as Q
import hashlib
import numpy as np
import pandas as pd
from source_s607 import require
from duration_s606 import calendar


from balance_s606 import accumulated,payments


def movement(b,role):
    """Price postings only. Each bar includes the gap held into it and the body held after its open."""
    o,c,x=[b[key].to_numpy(dtype=float) for key in ("open","close","position")]
    if role=="author":
        prior=np.r_[0.,x[:-1]]
        prev=np.r_[o[0],c[:-1]]
        changes=prior*np.log(o/prev)+x*np.log(c/o)
        total=np.cumsum(changes)
    else:
        require(role=="independent","role")
        changes=x*np.log(c/o)
        changes[1:]+=np.log(o[1:]/c[:-1])*x[:-1]
        total=np.empty_like(changes)
        part=0.
        for i,value in enumerate(changes):
            part+=float(value)
            total[i]=part
    require(np.isfinite(total).all(),"price path")
    return changes,total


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
        price,price_total=movement(b,role)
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
            movement_cut=price[start:last+1]
            price_original=float(price_total[last])-(float(price_total[start-1]) if start else 0.)
            price_fresh,price_exact=accumulated(movement_cut,role)
            fees=.0005*(1+int(not (marked or crosses)))
            dividends=.87*float(np.sum(b["div"].to_numpy()[start+1:last+1]))
            require(abs(price_original-price_fresh)<2.e-12 and
                    abs(float(price_exact)-price_original)<2.e-12 and
                    abs(price_original+dividends-fees-row.value)<2.e-12,"price components")
            proof=hashlib.sha256(cut.tobytes()+movement_cut.tobytes()).hexdigest()
            out.append((p,row.part,ticker,entry,clock[stop],marked,crosses,
                        float(row.value),fresh,str(exact),float(row.carry),proof,
                        price_original,price_fresh,str(price_exact),dividends,fees))
    require(not keyed and not trades,"missing movement")
    fields="path part ticker entry last mark crosses original fresh exact carry proof move move_fresh move_exact dividends fees".split()
    return pd.DataFrame(out,columns=fields)


def combine(rows):
    by_key=["path","ticker","entry"]
    data=pd.concat([x for x in rows if len(x)] or rows[:1],ignore_index=True)
    require(not data.duplicated(by_key).any(),"duplicate campaign")
    if len(data):
        ids=["ticker","entry","last","mark"]
        counts=data.groupby(ids)[["proof","exact","fresh","move_exact","move_fresh"]].nunique()
        require((counts==1).all().all(),"nonidentical cash flows")
    return data.sort_values(by_key).reset_index(drop=True)
