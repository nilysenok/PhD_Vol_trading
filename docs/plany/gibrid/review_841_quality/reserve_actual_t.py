"""Independent physical-key t diagnostic, strict past22 keys and no backsearch."""
from bisect import bisect_left
import math

def classify(days,rv,origins,name):
    if len(days)!=len(rv) or any(b<=a for a,b in zip(days,days[1:])):raise ValueError('ordered unique physical source keys')
    output=[]
    for origin in origins:
        stop=bisect_left(days,origin)
        if stop<22:output.append(-1);continue
        dates=days[stop-22:stop];values=rv[stop-22:stop]
        if any(not math.isfinite(float(v)) or v<=0 or (name=='IRAO' and str(d)=='2015-01-20') for d,v in zip(dates,values)):
            output.append(-1);continue
        units=[int(round(float(v)*1e12)) for v in values]
        output.append(int(17*sum(units[17:])>5*sum(units[:17])))
    return output

def load_source(path,endpoint,names):
    if endpoint not in ('2016-12-31','2018-12-31'):raise ValueError('DEV source only')
    import pandas as pd
    frame=pd.read_parquet(path,columns=['date','ticker','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(endpoint))])
    frame=frame.loc[frame.ticker.isin(names)].copy();frame['date']=pd.to_datetime(frame.date).dt.strftime('%Y-%m-%d')
    if not frame.date.between('2014-01-01',endpoint).all() or frame.duplicated(['date','ticker']).any():raise ValueError('source domain/duplicates')
    result={}
    for name in names:
        local=frame.loc[frame.ticker.eq(name)].sort_values('date')
        if local.empty:raise ValueError('missing original source name')
        result[str(name)]=(local.date.tolist(),local.rv.tolist())
    return result

def matrix(source,origins,names):
    columns=[classify(*source[str(name)],list(map(str,origins)),str(name)) for name in names]
    return list(map(list,zip(*columns)))
