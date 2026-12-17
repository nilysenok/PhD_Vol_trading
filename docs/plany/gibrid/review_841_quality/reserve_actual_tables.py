"""Literal independent per-key ledger/groups/daily/exposure, no production metrics."""
from hashlib import sha256
import math
from . import reserve_reference as R

def value_hash(value):
    import numpy as np
    return sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()
def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12):raise AssertionError(('numeric mismatch',a,b))
def compute(names,axis,y,forecast,t):
    if tuple(forecast)!=R.RULES or len(names)!=17:raise ValueError('literal24/original17')
    source={r:f.tolist() for r,f in forecast.items()};target=y.tolist();stats,gains=R.contributions(target,source)
    ledger={r:{k:stats[r][k] for k in ('loss','rmse','mae','n','zeros')} for r in R.RULES}
    for r in R.RULES:ledger[r].update(days=len(axis),sha256=value_hash(forecast[r]))
    annual_groups={};daily={}
    for r in R.RULES:
        for j,date in enumerate(axis):
            for i,name in enumerate(names):
                if not target[j][i]>0:continue
                delta=(stats[r]['cells'][j][i]-stats['B']['cells'][j][i])/(17*stats[r]['counts'][i])
                for label,key in [('ticker',str(name)),('month',str(date)[:7]),('t',str(t[j][i]))]:
                    row=annual_groups.setdefault((r,label,key),dict(n=0,dq=0.));row['n']+=1;row['dq']+=delta
    for r in R.REFS:
        for j,date in enumerate(axis):daily[(r,str(date))]=sum((stats[r]['cells'][j][i]-stats['S841']['cells'][j][i])/(17*stats[r]['counts'][i]) for i in range(17))
    return ledger,annual_groups,daily,stats,gains

def compare(actual,expected,fields):
    if set(actual)!=set(expected):raise AssertionError(('exact key domain',len(actual),len(expected),set(actual)^set(expected)))
    for key,row in expected.items():
        for field in fields:
            if field=='sha256':assert actual[key][field]==row[field]
            else:close(actual[key][field],row[field])
