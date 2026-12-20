"""Small synthetic source with all 17 names and no reader of historical observations."""
import pandas as pd
from events_s604 import SYMBOLS,require,QUOTES
from fixture01 import DAY,MON,aux_values,assemble,reference_steps,verify_selected,_descriptors,fingerprints

MODES=("cash","oracle","matrix")
DATES=list(pd.bdate_range("2016-03-01",periods=40))+list(pd.bdate_range("2020-03-02",periods=40))
TAIL=pd.Timestamp("2021-12-30")
CARRY=pd.Timestamp("2018-12-28")
EXIT=pd.Timestamp("2019-01-03")


def price(c,v=1,h=None,l=None):
    return float(c),float(h or c),float(l or c),float(c),float(v)


def pattern(k):
    # First eight rows are the 2^3 switches. High at 14 also tests exhausted A.
    a,b,c=(k&1,k&2,k&4) if k<8 else (1,1,1)
    rows=[price(100)]*12+[price(99)]*42
    rows[0]=price(100,h=104,l=96)
    rows[1]=price(99,13 if b else 1)
    rows[2]=price(101)
    rows[12:15]=[price(97),price(98.5),price(99 if a else 100,h=100 if k<8 else None)]
    rows[18]=price(99,h=99.5 if c else 99.875,l=98)
    rows[20]=price(99.25)
    rows[23]=price(99.75,h=99.875)
    if k in (8,9,10,11):
        # Same k, C20, C23 and all afternoon prices, toggling HB and ZB.
        rows[1]=price(99,13 if k==9 else 1)
        rows[2]=price(101,13 if k==8 else 1)
        rows[3]=price({8:99,9:101}.get(k,100))
        rows[20]=price(100 if k!=11 else 99)
        rows[23]=price(101)
    if k==12:
        rows[12:24]=[price(97)]*11+[price(99)]
    if k==13:
        rows[13]=price(104)
    if k==14:
        rows[8]=price(99,0)
    return rows


def make_days(kind):
    basic=set(pd.bdate_range("2014-10-01",periods=26))
    basic.update([DAY,MON])
    for y in range(2015,2022):
        basic.update(pd.bdate_range(f"{y}-01-06",periods=2))
    if kind=="matrix":
        basic.update(DATES)
        basic.update([TAIL,CARRY,EXIT])
        basic.update(pd.bdate_range(end=CARRY,periods=26))
        basic.update(pd.bdate_range(end=DAY,periods=27))
    return sorted(basic)


def block(day,i,kind):
    skip=set()
    rows=[price(100.)]*54
    rows[0]=price(100,h=105,l=95)
    if kind=="oracle" and i==0 and day==DAY:
        rows=pattern(15)
        rows[25:28]=[price(99.25),price(104),price(98)]
        rows[28:30]=[price(102),price(97)]
        rows[45]=price(101)
    if kind=="matrix" and day==DAY and i in (0,1):
        # Sale due from 17:20. A missing 17:40 close removes the evening right.
        rows=pattern(15)
        rows[25]=price(99.125+.125*i)
        rows[39]=price(135,12)
        rows[40:44]=[price(99),price(99),price(104),price(99)]
        # For C, close at 42 below f1. Use A/B elsewhere for the early-sale controls.
        rows[42]=price(98)
        skip={44,45} if i==0 else {44,45,46}
        rows[46]=price(101.875)
        rows[47]=price(102.125)
        rows[50]=price(100.)
    if kind=="matrix" and day in [*DATES,CARRY,EXIT,TAIL]:
        j=DATES.index(day) if day in DATES else {CARRY:80,EXIT:81,TAIL:82}[day]
        s=17*j+i+1
        k=(i+j)%17 if j<80 else 15
        rows=pattern(k)
        rows[25]=price(99.25+s*.000013)
        rows[26]=price(104)
        rows[27]=price(98)
        rows[28]=price(100.5+((137*s)%1501)*.0004)
        rows[29]=price(97.5+((83*s)%1489)*.0006)
        rows[45]=price(98+((117*s)%1423)*.002)
        rows[50]=price(99.75+s*.000014)
        if k==16:
            skip=({24},{25},{45},{45,46},set(range(45,54)))[(j//2)%5]
        if day in (CARRY,TAIL):
            skip=set(range(44,54))
            rows[26]=price(99.75)
            rows[27]=price(99.875)
            rows[28]=price(99.25)
            rows[29]=price(99.5)
            if day==TAIL:
                rows[43]=price(98.75)
    return [(day+pd.Timedelta(minutes=600+10*m),*r) for m,r in enumerate(rows) if m not in skip]
def generated(kind):
    require(kind in MODES,"artificial case")
    days = make_days(kind)
    blocks = []
    for i,name in enumerate(SYMBOLS):
        source = [r for d in days for r in block(d,i,kind)]
        frame = pd.DataFrame(source,columns=["vremya",*QUOTES])
        if name=="IRAO":
            mask = frame.vremya>=pd.Timestamp("2015-01-20")
            frame.loc[mask,QUOTES[:4]] *= 100
            frame.loc[mask,"volume"] /= 100
        frame.insert(0,"ticker",name)
        blocks.append(frame)
    raw = pd.concat(blocks,ignore_index=True)
    aux = aux_values(raw.sort_values("vremya",kind="stable"))
    aux["dividends"] = aux["dividends"].iloc[:1 if kind=="matrix" else 0].copy()
    views = assemble(raw,aux,reference_steps())
    evidence = verify_selected(views[3])
    return views,_descriptors(),dict(units=evidence,inputs=fingerprints(views))
