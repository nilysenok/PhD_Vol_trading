"""Small synthetic cases. No market path or externally supplied rows."""
import pandas as pd
from events_s607 import SYMBOLS,require,QUOTES
from fixture_s607 import bar,pattern,DAY,MON,DATES
from fixture01 import aux_values,assemble,reference_steps,verify_selected,_descriptors,fingerprints

MODES=("cash","oracle","matrix")
NUMBER={day:i for i,day in enumerate(DATES)}


def block(d,i,kind):
    rows=dict.fromkeys(range(54),bar(100))
    if d.year==2014:
        rows[0]=bar(100,h=105,l=95)
    if kind=="matrix":
        # No slot 46: no completed C118 signal on any of these days.
        rows.pop(46)
    if kind=="oracle" and d==DAY and i==0:
        rows.update(enumerate(pattern(8)))
        rows[15]=bar(111)
        rows.update(dict.fromkeys(range(16,44),bar(112)))
        rows[44]=bar(112.28)
        rows.pop(46)
    if kind=="matrix" and d in NUMBER:
        n=NUMBER[d]
        rows.update(enumerate(pattern(1+(i+n)%17)))
        serial=n*17+i+1
        rows[15]=bar(111)
        rows.update(dict.fromkeys(range(16,44),bar(112)))
        rows[44]=bar(112.+((serial*137)%2027-1013)*.001)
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
