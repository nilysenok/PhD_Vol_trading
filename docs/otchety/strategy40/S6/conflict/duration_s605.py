"""Calendar weekdays after purchase, with no synthetic fill at day six."""
import numpy as np
import pandas as pd
from source_s605 import STEP,require

FIELDS="path ticker entry stop marked sixth days over6 delayed".split()


def duration(entry,stop,role):
    day=entry.normalize()
    if role=="author":
        x=day.to_datetime64().astype("datetime64[D]")+1
        y=stop.to_datetime64().astype("datetime64[D]")+1
        count=int(np.busday_count(x,y))
        sixth=pd.Timestamp(np.busday_offset(x,5,roll="forward"))+60*STEP
    else:
        require(role=="independent","role")
        cursor=day
        sixth=None
        n=count=0
        while cursor<stop.normalize() or sixth is None:
            cursor+=pd.Timedelta(days=1)
            if cursor.weekday()<5:
                n+=1
                count+=int(cursor<=stop.normalize())
                if n==6:
                    sixth=cursor+pd.Timedelta(hours=10)
    return sixth,count,count>6,stop>sixth


def calendar(paths,role):
    out=[]
    for p,item in paths.items():
        end=item["positions"].groupby("ticker").vremya.max()+STEP
        for t in item["trades"].itertuples():
            marked=pd.isna(t.vyhod)
            stop=end[t.ticker] if marked else t.vyhod
            require(t.vhod<stop<=end[t.ticker],"holding interval")
            out.append((p,t.ticker,t.vhod,stop,marked,*duration(t.vhod,stop,role)))
    return pd.DataFrame(out,columns=FIELDS)
