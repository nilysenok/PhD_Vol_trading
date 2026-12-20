"""Small analytic oracle, null and rotated participation matrix. No data files."""
import pandas as pd
from source_s603 import SYMBOLS,require,QUOTES
from fixture01 import DAY,MON,aux_values,assemble,reference_steps,verify_selected,_descriptors,fingerprints

MODES = ("cash","oracle","matrix")
DATES = list(pd.bdate_range("2016-03-01",periods=46))+list(pd.bdate_range("2020-03-02",periods=46))
TAIL = pd.Timestamp("2021-12-30")
CARRY = pd.Timestamp("2018-12-28")
EXIT = pd.Timestamp("2019-01-03")


def price(c,v=1,h=None,l=None):
    return float(c),float(h or c),float(l or c),float(c),float(v)


def pattern(k):
    rows=[price(101)]*47
    if k==0:
        rows[6]=price(132,12)
        rows[-1]=price(105)
    if k in (1,2,7,8,14,15,16):
        rows[0]=price(99) if k!=2 else (100.,100.,99.,99.,1.)
        rows[-1]=price(102 if k!=7 else 101)
    if k==3:
        rows[-1]=price(102)
    if k in (4,5,9,10):
        first,h,x,y={4:(99,100.5,1,4),5:(99.75,100.5,4,1),
                     9:(99,129,10,1),10:(99,120,1,4)}[k]
        rows[45]=price(first,x)
        rows[46]=price(100.5,y,h=h)
    if k==6:
        rows[12]=price(99,h=103)
    if k==8:
        rows[0]=price(99,100)
    if k==11:
        rows[-1]=price(99)
    if k==12:
        rows[6]=price(101,0)
    if k==13:
        rows[0]=price(99)
        rows[-1]=price(100.)
    return rows


def band(rows):
    rows[30:47]=[price(102,h=104,l=100)]*17


def make_days(kind):
    basic = set(pd.bdate_range("2014-10-01",periods=26))
    basic.update([DAY,MON])
    for y in range(2015,2022):
        basic.update(pd.bdate_range(f"{y}-01-06",periods=2))
    if kind=="oracle":
        basic.add(DAY-pd.offsets.BDay())
    if kind=="matrix":
        basic.update(DATES)
        basic.update(t-pd.offsets.BDay() for t in (DATES[0],DATES[46],TAIL))
        basic.update([TAIL,CARRY,EXIT])
        basic.update(pd.bdate_range(end=CARRY,periods=26))
    return sorted(basic)


def block(day,i,kind):
    skip = set()
    rows = [price(100.)]*54
    if day.year==2014:
        rows[0] = price(100,h=105,l=95)
    if kind=="oracle" and i==0:
        if day==DAY-pd.offsets.BDay():
            band(rows)
        if day==DAY:
            rows[:47] = pattern(1)
        if day==MON:
            rows = [price(102.)]*54
    if kind=="matrix" and day in {d-pd.offsets.BDay() for d in (DATES[0],DATES[46],CARRY,TAIL)}:
        band(rows)
    if kind=="matrix" and day in [*DATES,CARRY,EXIT,TAIL]:
        j = DATES.index(day) if day in DATES else {CARRY:92,EXIT:93,TAIL:94}[day]
        serial = (j//2)*17+i+1
        if not j%2:
            k = (j//2+i)%17
            rows[:47] = pattern(k)
            rows[50:] = [price(100.+serial*0.00011)]*4
            if k==14:
                skip = {10}
            if k==15:
                skip = {50}
            if k==16:
                skip = {50,51,52,53}
        else:
            band(rows)
            rows[0] = price(102.)
            rows[1] = price(99.+((serial*137)%1009)*.002)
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
