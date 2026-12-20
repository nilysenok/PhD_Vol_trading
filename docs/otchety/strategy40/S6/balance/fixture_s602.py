"""Small analytic oracle, null and rotated participation matrix. No data files."""
import pandas as pd
from source_s602 import SYMBOLS,require,QUOTES
from fixture01 import DAY,MON,aux_values,assemble,reference_steps,verify_selected,_descriptors,fingerprints

MODES = ("cash","oracle","matrix")
DATES = list(pd.bdate_range("2016-03-01",periods=46))+list(pd.bdate_range("2020-03-02",periods=46))
TAIL = pd.Timestamp("2021-12-30")
CARRY = pd.Timestamp("2018-12-28")
EXIT = pd.Timestamp("2019-01-03")


def price(c,v=1,h=None,l=None):
    return float(c),float(h or c),float(l or c),float(c),float(v)


def pattern(k):
    morning = [price(99,h=100,l=96)]*12
    mid = [price(99)]*18
    late = [price(99)]*8+[price(101)]*9
    if k==0:
        morning[6] = price(125,6)
    if k==2:
        mid = [price(101)]*18
    if k==3:
        late = [price(99)]*9+[price(101,2)]*8
    if k==4:
        late = [price(99,2)]*8+[price(101)]*9
    if k==5:
        late = [price(99,h=105)]*16+[price(101)]
    if k==6:
        late = [price(101,l=96)]*17
    if k in (7,8,9):
        mid[:2] = [price(101,h=103 if k==8 else 101),price(100,h=105)]
        late[-1] = price(102)
    if k==9:
        late = [price(99)]*16+[price(104)]
    if k==10:
        late = [price(99)]*7+[price(101)]*5+[price(103)]*5
    if k in (11,12):
        late[-1] = price(99)
    if k==12:
        late = [price(99)]*17
    if k==13:
        mid[10] = price(99,0.)
    return morning+mid+late


def make_days(kind):
    basic = set(pd.bdate_range("2014-10-01",periods=26))
    basic.update([DAY,MON])
    for y in range(2015,2022):
        basic.update(pd.bdate_range(f"{y}-01-06",periods=2))
    if kind=="matrix":
        basic.update(DATES)
        basic.update([TAIL,CARRY,EXIT])
        basic.update(pd.bdate_range(end=CARRY,periods=26))
    return sorted(basic)


def block(day,i,kind):
    skip = set()
    rows = [price(100.)]*54
    if day.year==2014:
        rows[0] = price(100,h=105,l=95)
    if kind=="oracle" and i==0:
        if day==DAY:
            rows[:47] = pattern(7)
        if day==MON:
            rows = [price(102.)]*54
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
            rows[:47] = pattern(12)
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
