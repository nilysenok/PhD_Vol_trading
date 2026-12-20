"""The fixed seventeen possibilities. No market imports or file I/O."""
import pandas as pd

DAY=pd.Timestamp("2018-03-16")
MON=DAY+pd.offsets.BDay(1)


def bar(c,*,o=None,h=None,l=None,v=1):
    return tuple(float(x) if x is not None else float(c) for x in (o,h,l,c,v))


def pattern(number):
    if not 1<=number<=17:
        raise ValueError("template")
    a,b,c=f"{min(number-1,7):03b}"
    x=106 if a=="1" else 104
    early=[94,x,98,102] if c=="1" else [94,98,x,102]
    top=110 if b=="1" else 109
    bottom=89
    late=[96,104,101,103]
    v=1
    if number==9:
        early[0]=96
    elif number in (10,11):
        v=5 if number==10 else 7
    elif number in (12,13):
        bottom=number+78
    elif number==14:
        top=112
    elif number in (15,16):
        late[1:3]=[84+number,104]
    elif number==17:
        early=[106,94,102,98]
    rows=[bar(90,v=v),bar(110),*([bar(100)]*4)]
    for i,close in enumerate(early+late):
        high,low=(top,bottom) if i==0 else (110,90) if i==4 else (max(close,100),min(close,100))
        rows.append(bar(close,o=100,h=high,l=low))
    return rows+[bar(111,o=103,h=112,l=102)]


DATES=tuple(d for y in range(2015,2022) for d in pd.bdate_range(f"{y}-03-02",periods=17))
