"""Immutable independently written pointwise X8 prefix machinery, no author fit."""
import pandas as pd
import math
from c109_independent_fit import bin_features
from c108_independent_features import prepare,at_time,levels,primitive
from c107_independent_features import noon_features

INDEPENDENCE='Own107/108 features reused unchanged; only inherited c103 standard-day ETL shared.'


def fresh_rows(context):
    result=[]
    for day in context['calendar']:
        if day.weekday()>4:
            continue
        clock=day+pd.Timedelta(hours=12)
        for ticker,point in at_time(context,clock).items():
            row=dict(point);times=context['arrays'][ticker]['times']
            i=int(times.searchsorted(clock-pd.Timedelta(minutes=10)))
            exact=i<len(times) and times[i]==clock-pd.Timedelta(minutes=10) and context['arrays'][ticker]['volume'][i]>0
            row['signal_bar']=i if exact else None
            row.update(primitive_ready='C' in point,reason='ready' if row['ready'] else 'primitive_undefined',
                       joint_ready=False,peer_details=[])
            history=context['history'][ticker];j=int(history.index.searchsorted(day,side='left'))-1
            previous={} if j<0 else history.iloc[j].to_dict()
            lv={k:float(previous.get(v,math.nan)) for k,v in dict(P='P',A='atr20',Q0='vol20',S1='S1',S2='S2').items()}
            lv.update(R1=2*lv['P']-float(previous.get('low',math.nan)),
                      R2=lv['P']+float(previous.get('high',math.nan))-float(previous.get('low',math.nan)))
            row['levels']=lv;row.update(lv)
            if not row['ready']:
                row['C']=row['W']=math.nan
            row.update({'x'+str(k):row['features'][k] if row['ready'] else math.nan for k in range(8)})
            row.update({'b'+str(k):b for k,b in enumerate(bin_features([row['features']])[0] if row['ready'] else [-1]*8)})
            result.append(row)
        joint=all(r['ready'] for r in result[-len(context['frames']):])
        for row in result[-len(context['frames']):]:
            row['joint_ready']=joint
    return result
