"""Own lossless C110 evidence encoding BEFORE nullable DataFrame inference."""
import json
import math
import numbers
import numpy as np
import pandas as pd

EXACT={'FY','FU','numerator','denominator','ticks','target_ticks','utility','utility_ticks',
       'gain_numerator','gain_denominator','residual_sum','sum','leaf','f0'}
INDEX={'bar','entry_bar','exit_bar','window_start','window_end','year','n','campaign','acceptance_bar',
       'selected_order','target','b0','b1','b2','b3'}


def default(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,pd.Timestamp):return value.isoformat()
    raise TypeError(type(value).__name__)


def canonical(value):
    return json.dumps(value,default=default,sort_keys=True,separators=(',',':'),allow_nan=False)


def encoded(key,value):
    if key in EXACT and value is not None and value is not pd.NA:
        if isinstance(value,str):exact_integer(value)
        elif not isinstance(value,numbers.Integral) or isinstance(value,(bool,np.bool_)):
            raise ValueError('exact field was not an integer before encoding: '+key)
    if isinstance(value,(bool,np.bool_)):return bool(value)
    if isinstance(value,numbers.Integral):return str(int(value)) if key in EXACT or abs(int(value))>=2**53 else int(value)
    if isinstance(value,(dict,list,tuple,np.ndarray)):return canonical(value.tolist() if isinstance(value,np.ndarray) else value)
    return value


def frame(records,columns=None):
    rows=[{k:encoded(k,v) for k,v in row.items()} for row in records]
    names=list(columns) if columns is not None else list(dict.fromkeys(k for row in rows for k in row))
    output={}
    for key in names:
        values=[row.get(key) for row in rows]
        actual=[v for v in values if v is not None and v is not pd.NA]
        # Explicit nullable indexes preserve integer identity AND Parquet round-trip dtype.
        if key in INDEX and all(isinstance(v,numbers.Integral) and not isinstance(v,bool) for v in actual):
            output[key]=pd.array(values,dtype='Int64')
        else:output[key]=pd.Series(values) if values else pd.Series([],dtype=object)
    return pd.DataFrame(output,columns=names)


def snapshots(values):
    rows=[]
    for year,s in sorted(values.items()):
        rows.append(dict(year=year,cutoff=pd.Timestamp(s['cutoff']),n=s['n'],status=s['status'],
            model_id=s['model_id'],selected_ids=canonical(s['selected_ids']),model_json=canonical(s['model']),snapshot_json=canonical(s)))
    return frame(rows,['year','cutoff','n','status','model_id','selected_ids','model_json','snapshot_json'])


def exact_integer(value):
    if not isinstance(value,str):raise ValueError('canonical integer string required')
    result=int(value)
    if str(result)!=value:raise ValueError('noncanonical exact integer')
    return result
