"""Pure reader for SHA-bound projections and comparison of separately computed paths."""
from io import BytesIO
from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'preflight'))
from envelope import TEMP,KRUGI,ROLES,require,sha
sys.path.insert(0,str(KRUGI))
from c131_budget import checked_bytes,parse_entry
from cashflow import PATHS,reduce
from relationships import KEYS,attach

BOOK = 'positions dni source_calendar rate ledger trades best5_selected'.split()


def read(root,files,name):
    require(name in files and root in (root/name).parents and (root/name).resolve()==root/name,'path')
    data = checked_bytes(root/name)
    require(sha(data)==files[name],'file SHA '+name)
    return data


def table(root,files,name):
    return pd.read_parquet(BytesIO(read(root,files,name)))


def location(files,p,key,view='primary'):
    start = 'selected/id_'+('C131:'+p+'-S6').encode().hex()+'_'
    end = '/'+view+'/'+key+'.parquet'
    f, = [name for name in files if name.startswith(start) and name.endswith(end)]
    return f


def measure(role,root,files,progress):
    flow = table(root,files,'analysis/flow.parquet')
    def book(p):
        return {key:table(root,files,location(files,p,key)) for key in BOOK}
    values = attach(role,reduce(role,book,flow,progress))
    daily = table(root,files,'analysis/daily.parquet')
    daily = daily[['p','i','d','net','exp','rf','x','fee','sync']].rename(columns={'i':'t','x':'xs'})
    daily['i'] = daily.p.map({k:j for j,k in enumerate(PATHS)})
    daily['d'] = daily.d.dt.strftime('%Y-%m-%d')
    combined = values['D'].merge(daily,on=['i','t','d'],validate='one_to_one')
    require(len(combined)==len(values['D'])==len(daily),'daily coverage')
    for k in ('net','exp','rf','xs','fee'):
        require((abs(combined[k+'_x']-combined[k+'_y'])<=2e-12).all(),'daily '+k)
    require(set(values)==set(KEYS),'inventory')
    for key,frame in values.items():
        fields = KEYS[key].split()
        require(not frame.duplicated(fields).any() and not frame[fields].isna().any().any(),'key '+key)
        if key=='L':
            for field in ('i','j','overlap'):
                frame[field] = frame[field].astype('int64')
        values[key] = frame.sort_values(fields).reset_index(drop=True)
    return values


def compare(first,second):
    require(set(first)==set(second)==set(KEYS),'comparison inventories')
    report = {}
    for k in KEYS:
        x,y = first[k],second[k]
        require(list(x)==list(y) and x.index.equals(y.index),'shape '+k)
        worst = 0.
        for col in x:
            a,b = x[col],y[col]
            require(a.isna().equals(b.isna()),'missing '+k+' '+col)
            if str(a.dtype)=='float64':
                require(str(b.dtype)=='float64','dtype '+col)
                mask = a.notna()
                left,right = a.loc[mask].to_numpy(),b.loc[mask].to_numpy()
                delta = abs(left-right).max(initial=0.)
                require(np.isfinite(delta) and delta<=2.e-12 and np.array_equal(np.sign(left),np.sign(right)),
                        'money '+k+' '+col)
                worst = max(worst,float(delta))
            else:
                require(a.dropna().tolist()==b.dropna().tolist(),'field '+k+' '+col)
        report[k] = dict(rows=len(x),max_abs=worst)
    return report


def artificial(kind):
    require(kind in ('cash','positive'),'generated only')
    events = list(map(parse_entry,checked_bytes(HERE.parent/f'preflight/check02-{kind}.jsonl').splitlines()))
    require(events[0]['scope']=='generated' and events[-1]['event']=='PASS','generated receipt')
    base = Path(events[2]['root'])
    require(base.parent==TEMP and base.name.startswith('bridge-') and base.resolve()==base,'generated path')
    output = []
    for r in ROLES:
        files, = [e['files'] for e in events if e['event']=='PUBLISHED' and e['role']==r]
        output.append(measure(r,base/r,files,lambda *a,**kw:None))
    return output


if __name__=='__main__':
    for kind in ('cash','positive'):
        print(kind,compare(*artificial(kind)),flush=True)
