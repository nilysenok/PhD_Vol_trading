"""Artificial exercises only. The 17 rotations are the unchanged CARD06 panel."""
import pandas as pd
from events_s606 import SYMBOLS,require,QUOTES
from fixture01 import DAY,MON,aux_values,assemble,reference_steps,verify_selected,_descriptors,fingerprints

MODES=("cash","oracle","matrix")
DATES=tuple(d for y in range(2015,2022) for d in pd.bdate_range(f"{y}-03-02",periods=34))
WINDOWS=set(DATES[::2])
NUMBER={d:i for i,d in enumerate(DATES[1::2])}
ZONE=(98,99,100,101,102,100.5)


def bar(c,*,o=None,h=None,l=None,v=1):
    return tuple(float(x) if x is not None else float(c) for x in (o,h,l,c,v))


def pattern(number):
    require(1<=number<=17,"template")
    a,b,c=f"{min(number-1,7):03b}"
    x=99.5 if a=="1" else 98.5
    y=100.625 if b=="1" else 101.25
    z=98 if c=="1" else 100.625
    rows=[bar(x,o=100,h=100,l=2*x-100),bar(x,h=100,l=2*x-100),bar(98.5,h=100,l=97),
          bar(y),bar(z),bar(100.625),bar(100.625),bar(100.625),bar(100.75)]
    if number==9:
        rows[0]=bar(99.5,o=100,h=102,l=97)
    if number==10:
        rows[2]=bar(99.5)
    if number==11:
        rows[8]=bar(101.25)
    if number==12:
        rows[0]=bar(99.5,o=100.5,h=100.5,l=98.5)
    if number==13:
        rows[3:8]=[bar(100)]*5
    if number==14:
        rows[3:6]=[bar(100)]*3
        rows[7]=bar(98)
    if number==15:
        rows[3:9]=[bar(98)]*6
    if number==16:
        rows[3]=bar(101)
    if number==17:
        rows[4]=bar(100.625,h=113.75)
    return rows


def block(d,i,kind):
    rows=dict.fromkeys(range(54),bar(100))
    if d.year==2014:
        rows[0]=bar(100,h=105,l=95)
    if (kind=="oracle" and d==DAY-pd.offsets.BDay() and i==0) or (kind=="matrix" and d in WINDOWS):
        rows={41+j:bar(c) for j,c in enumerate(ZONE)}
    if kind=="oracle" and d==DAY and i==0:
        rows.update(enumerate(pattern(8)))
        rows[44]=bar(101)
    if kind=="matrix" and d in NUMBER:
        n=NUMBER[d]
        rows.update(enumerate(pattern(1+(i+n)%17)))
        serial=n*17+i+1
        rows[44]=bar(99.+((serial*137)%2027)*.001)
        rows[10]=bar(100)
    return [(d+pd.Timedelta(minutes=600+10*j),*b) for j,b in sorted(rows.items())]


def artificial(kind):
    require(kind in MODES,"artificial case")
    days=set(pd.bdate_range("2014-10-01",periods=26))
    for y in range(2015,2022):
        days.update(pd.bdate_range(f"{y}-01-06",periods=2))
    if kind=="matrix":
        days.update(DATES)
    if kind=="oracle":
        days.update([DAY-pd.offsets.BDay(),DAY,MON])
    days=sorted(days)
    blocks=[]
    for i,name in enumerate(SYMBOLS):
        source=[r for d in days for r in block(d,i,kind)]
        frame=pd.DataFrame(source,columns=["vremya",*QUOTES])
        if name=="IRAO":
            mask=frame.vremya>=pd.Timestamp("2015-01-20")
            frame.loc[mask,QUOTES[:4]]*=100
            frame.loc[mask,"volume"]/=100
        frame.insert(0,"ticker",name)
        blocks.append(frame)
    return pd.concat(blocks,ignore_index=True)


def generated(kind):
    raw=artificial(kind)
    aux=aux_values(raw.sort_values("vremya",kind="stable"))
    aux["dividends"]=aux["dividends"].iloc[:1 if kind=="matrix" else 0].copy()
    views=assemble(raw,aux,reference_steps())
    evidence=verify_selected(views[3])
    return views,_descriptors(),dict(units=evidence,inputs=fingerprints(views))
