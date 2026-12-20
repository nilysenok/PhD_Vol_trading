"""Generated null, single purchase and rotation of seventeen templates. No market input."""
import pandas as pd
from source_s605 import SYMBOLS,require,QUOTES
from fixture01 import DAY,MON,aux_values,assemble,reference_steps,verify_selected,_descriptors,fingerprints
from examples_s605 import pattern,quote

MODES=("cash","oracle","matrix")
DATES=tuple(d for y in range(2015,2022) for d in pd.bdate_range(f"{y}-03-02",periods=34))
TAIL=pd.Timestamp("2021-12-30")
CARRY=pd.Timestamp("2018-12-28")
EXIT=pd.Timestamp("2019-01-03")
AUX=pd.Timestamp("2020-06-05")
WARM={t-pd.offsets.BDay() for t in (*DATES[::34],CARRY,TAIL)}
WHEN={t:j for j,t in enumerate((*DATES,CARRY,EXIT,TAIL))}


def band(rows):
    rows[30:47]=[quote(102,h=104,l=100)]*17


def make_days(kind):
    basic=set(pd.bdate_range("2014-10-01",periods=26))
    basic.update([DAY,MON])
    for y in range(2015,2022):
        basic.update(pd.bdate_range(f"{y}-01-06",periods=2))
    if kind=="matrix":
        basic.update(WHEN)
        basic.update(WARM)
        basic.add(AUX)
        basic.update(pd.bdate_range(end=CARRY,periods=26))
    return sorted(basic)


def block(day,i,kind):
    skip=set()
    rows=[quote(100.)]*54
    if day.year==2014:
        rows[0]=quote(100,h=105,l=95)
    if kind=="oracle" and i==0:
        if day==DAY:
            rows[:47]=pattern(7)
        if day==MON:
            rows=[quote(102.)]*54
            rows[0]=quote(102,h=106,l=98)
    if kind=="matrix" and day in WARM:
        band(rows)
    if kind=="matrix" and day==AUX:
        rows[:47]=pattern(7)
        if i%2:
            rows[29]=quote(99,0)
        else:
            skip={23}
    if kind=="matrix" and day in WHEN:
        j=WHEN[day]
        serial=(j//2)*17+i+1
        k=(j//2+i)%17
        if not j%2:
            rows[:47]=pattern(k)
            if k==14:
                # The previous band's real C118 case from the third synthetic experiment.
                rows[:47]=[quote(101.)]*47
                rows[6]=quote(132,v=12)
                rows[46]=quote(105.)
            rows[50:]=[quote(100.+serial*.00011)]*4
            if k==15:
                skip={50,51,52,53}
            if k==16:
                skip={50}
        else:
            band(rows)
            rows[:12]=[quote(99.+((serial*137)%1009)*.002)]*12
            if k==7:
                rows[0]=quote(102.)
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
