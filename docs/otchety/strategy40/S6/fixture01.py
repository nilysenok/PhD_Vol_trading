"""Generate all 17 synthetic instruments without a market provider."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from source01 import SYMBOLS, require
from units01 import verify_selected
PRE = Path(__file__).resolve().parent/"preflight"
sys.path.insert(0,str(PRE))
from fixture import aux_values, reference_steps
from r_inputs import assemble, fingerprints
from c131_generated import _descriptors

DAY = pd.Timestamp("2018-02-16")
MON = pd.Timestamp("2018-02-19")
ACTIVE = [pd.Timestamp(f"{year}-12-28") for year in (2015,2016,2017,2018)]
ACTIVE += list(pd.to_datetime(["2019-01-03","2019-12-27","2020-12-28","2021-12-30"]))
FORMS = (
    [(110.,112.,111.,1.),(110.25,111.5,111.25,1.),(110.5,111.75,111.25,1.)],
    [(110.,111.,110.,1.),(109.,110.,109.,1.),(110.,111.,110.,1.)],
    [(110.,111.,110.,1.),(105.,110.,109.,1.),(110.,111.,110.,1.)],
    [(108.,108.,108.,1.),(108.,108.,108.,1.),(111.,111.,111.,4.)],
    [(108.,108.,108.,9.),(111.,111.,111.,1.),(111.,111.,111.,1.)],
    [(110.,112.,111.,1.),(110.25,111.5,111.25,1.),(110.5,113.,111.25,1.)],
)


def tile(when,form=None,after=None,opening=100.,exit_price=102.):
    out=[]
    for minute in range(600,1140,10):
        p,v=100.,1.
        low,high=(95.,105.) if minute==600 else (100.,100.)
        if form is not None:
            low=high=p
            if minute==660:
                low=high=p=110.
                v=3.
            elif 660<minute<1070:
                low=high=p=110.5
            elif 1070<=minute<1100:
                low,high,p,v=FORMS[form][(minute-1070)//10]
            elif minute>=1100:
                low=high=p=opening
        if after and minute<=610:
            low=high=p=exit_price
        out.append((when+pd.Timedelta(minutes=minute),p,high,low,p,v))
    return out


def prices(kind):
    require(kind in ("oracle","edge","cash"),"synthetic S6-01 scenario only")
    days=set(pd.bdate_range("2014-10-01",periods=26))
    days.update(pd.bdate_range(end=DAY-pd.Timedelta(days=1),periods=26))
    days.update([DAY,MON])
    days.update(pd.bdate_range(f"{y}-01-05",periods=2)[0] for y in range(2015,2022))
    days.update(pd.bdate_range(f"{y}-01-05",periods=2)[1] for y in range(2015,2022))
    if kind=="edge":
        for when in ACTIVE:
            days.update(pd.bdate_range(end=when,periods=27))
            if when.year!=2021 and when.year!=2018:
                days.add(when+pd.offsets.BDay())
        # Leave a genuine cross-year carry before the first own opening in 2019.
        days={d for d in days if d<=ACTIVE[3] or d.year!=2018}
    frames=[]
    for i,ticker in enumerate(SYMBOLS):
        records=[]
        for d in sorted(days):
            form=None
            after=False
            if kind=="oracle" and not i:
                form=0 if d==DAY else None
                after=d==MON
            if kind=="edge":
                if d in ACTIVE and d!=ACTIVE[4]:
                    form=(i+ACTIVE.index(d))%len(FORMS)
                after=any(d==v+pd.offsets.BDay() for v in ACTIVE)
                if d==ACTIVE[4]:
                    after=True
            slots=tile(d,form,after,opening=100.+i*.03125,exit_price=102.-i*.11)
            if kind=="edge" and form is not None:
                if i==6:
                    slots=[r for r in slots if r[0].hour!=18 or r[0].minute!=0]
                if i==7:
                    slots=[r for r in slots if r[0].hour!=18 or r[0].minute!=20]
                if i==8:
                    slots=[r for r in slots if r[0].hour!=18 or r[0].minute<20]
                if i==9:
                    slots=[(*r[:5],0.) if r[0].hour==18 and r[0].minute==10 else r for r in slots]
            records.extend(slots)
        frame=pd.DataFrame(records,columns=["vremya","open","high","low","close","volume"])
        if ticker=="IRAO":
            mask=frame.vremya>=pd.Timestamp("2015-01-20")
            frame.loc[mask,["open","high","low","close"]] *= 100
            frame.loc[mask,"volume"] /= 100
        frame.insert(0,"ticker",ticker)
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)


def generated(kind):
    raw=prices(kind)
    aux=aux_values(raw)
    if kind=="edge":
        aux["dividends"]=pd.DataFrame(dict(ticker=["AFLT","IRAO","SBER"],
            last_cum=pd.to_datetime(["2014-10-03","2016-12-28","2018-12-28"]),dps=[.4,40.,.15]))
    else:
        aux["dividends"]=aux["dividends"].iloc[:0].copy()
    views=assemble(raw,aux,reference_steps())
    evidence=verify_selected(views[3])
    return views,_descriptors(),dict(units=evidence,inputs=fingerprints(views))
