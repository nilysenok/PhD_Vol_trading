"""Independent source/calendar construction of K839 bank and morning inputs."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.screen591 import source
from metadata import versions

BASE=Path(__file__).resolve().parents[1]
STATES=versions()


def morning(frame,names,s):
    n=len(s);B=np.full((n,17),np.nan);path=np.full((n,17,22),np.nan);ready=np.zeros((n,17),bool)
    present=np.zeros_like(ready);first=np.full((n,17),np.datetime64('NaT'),dtype='datetime64[D]');last=first.copy()
    for j,name in enumerate(names):
        own=frame.loc[frame.ticker==name].sort_values('date');d=own.date.to_numpy(dtype='datetime64[D]');rv=own.rv.to_numpy()
        valid=np.isfinite(rv)&(rv>0)
        if name=='IRAO':valid&=d!=np.datetime64('2015-01-20')
        positions=np.searchsorted(d,s)
        for k,pos in enumerate(positions):
            present[k,j]=pos<len(d) and d[pos]==s[k]
            observed=rv[:pos][valid[:pos]]
            if len(observed):B[k,j]=np.mean(observed)
            if pos>=22 and valid[pos-22:pos].all():
                path[k,j]=rv[pos-22:pos];B[k,j]=np.mean(path[k,j]);ready[k,j]=True
                first[k,j]=d[pos-22];last[k,j]=d[pos-1]
    a=np.full_like(path,np.nan)
    a[ready]=np.sqrt(22)*path[ready]/np.sum(path[ready],axis=1,keepdims=True)
    fields=dict(source_known=np.zeros(n,bool),source_level=np.full(n,np.nan),source_row_age_days=np.full(n,np.nan),source_capture_utc=np.full(n,'',dtype='U14'),source_capture_local_date=np.full(n,np.datetime64('NaT'),dtype='datetime64[D]'),source_last_row=np.full(n,np.datetime64('NaT'),dtype='datetime64[D]'),source_sha256=np.full(n,'',dtype='U64'))
    for k,day in enumerate(s):
        date=pd.Timestamp(day).date();eligible=[row for row in STATES if row['local']<date]
        if not eligible:continue
        row=eligible[-1];fields['source_known'][k]=True;fields['source_level'][k]=row['level'];fields['source_row_age_days'][k]=(date-row['last']).days
        fields['source_capture_utc'][k]=row['capture_utc'];fields['source_capture_local_date'][k]=np.datetime64(row['local']);fields['source_last_row'][k]=np.datetime64(row['last']);fields['source_sha256'][k]=row['sha256']
    known=fields['source_known'];q=np.full(n,np.nan);q[known]=np.tanh(np.log(fields['source_level'][known]/100))
    elapsed=(s-np.datetime64('2014-01-01')).astype(float)
    c=np.column_stack([fields['source_row_age_days']/365,elapsed/(5*365.25),np.sin(2*np.pi*elapsed/365.25),np.cos(2*np.pi*elapsed/365.25)])
    return dict(names=np.array(names),s=s,B=B,raw_path=path,a=a,ready=ready,origin_recorded=present,history_first=first,history_last=last,**fields,q=q,c=c)


def bank(tag,cut):
    yr={'full':2016,'T2019':2018}[tag];cut=np.datetime64(cut,'D')
    frame=source(f'{yr}-12-31');frame=frame[frame.date<pd.Timestamp(cut)]
    names=sorted(frame.ticker.unique());s=np.unique(frame.date.to_numpy(dtype='datetime64[D]'));s=s[s>=np.datetime64('2014-07-11')]
    data=morning(frame,names,s);Y=np.full((len(s),17,3),np.nan);v=np.full(Y.shape,np.datetime64('NaT'),dtype='datetime64[D]')
    for j,name in enumerate(names):
        own=frame[frame.ticker==name].sort_values('date');dates=own.date.to_numpy(dtype='datetime64[D]');rv=own.rv.to_numpy()
        at=np.searchsorted(dates,s)
        for k,h in enumerate((1,5,22)):
            exists=(at+h<len(dates))&(dates[np.minimum(at,len(dates)-1)]==s)
            Y[exists,j,k]=rv[at[exists]+h];v[exists,j,k]=dates[at[exists]+h]
    quality=np.isfinite(Y)&(Y>0)&~((np.array(names)[None,:,None]=='IRAO')&(v==np.datetime64('2015-01-20')))
    masks=dict(origin_absent=data['origin_recorded'].all(axis=1),past22_unknown=data['ready'].all(axis=1),source_unknown=data['source_known'],target_quality=quality.all(axis=(1,2)),target_not_mature=(~np.isnat(v)&(v<cut)).all(axis=(1,2)),horizon_order=((s[:,None]<v[:,:,0])&(v[:,:,0]<v[:,:,1])&(v[:,:,1]<v[:,:,2])).all(axis=1))
    take=np.logical_and.reduce(list(masks.values()))
    reasons=['|'.join(name for name,valid in masks.items() if not valid[k]) or 'ACCEPT' for k in range(len(s))]
    result={name:value if name=='names' else value[take] for name,value in data.items()}
    result.update(Y=Y[take],v=v[take],candidate_s=s,candidate_mask=take,candidate_reason=np.asarray(reasons,dtype='U160'),cut=cut)
    return result


def compare(actual,expected):
    for key,value in expected.items():
        assert key in actual,key
        if np.asarray(value).dtype.kind=='f':np.testing.assert_allclose(actual[key],value,atol=1e-13,rtol=1e-13,equal_nan=True,err_msg=key)
        else:np.testing.assert_array_equal(actual[key],value,err_msg=key)


def verify_hash(actual,tag,cut):
    digest=sha256(json.dumps(dict(tag=tag,cut=str(np.datetime64(cut,'D'))),sort_keys=True).encode())
    for key in sorted(k for k in actual if k!='bank_hash'):
        a=np.asarray(actual[key]);digest.update(key.encode());digest.update(a.dtype.str.encode());digest.update(str(a.shape).encode());digest.update(a.tobytes(order='C'))
    assert digest.hexdigest()==str(actual['bank_hash'])


def main():
    paths=sorted((BASE/'early_836').glob('bank_*.npz')) if (BASE/'early_836').exists() else []
    if not paths:paths=sorted((BASE/'warm_836').glob('bank_*.npz'))
    report=[]
    for path in paths:
        with np.load(path) as a:actual={k:a[k] for k in a.files}
        tag=path.stem.split('_')[1];cut=actual['cut']
        expected=bank(tag,cut);compare(actual,expected);verify_hash(actual,tag,cut)
        report.append(dict(file=path.name,rows=len(actual['s']),captures=len(np.unique(actual['source_capture_utc'])),passed=True))
    assert report
    queries=[]
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    for path in sorted((BASE/'early_836').glob('query_*.npz')):
        with np.load(path) as a:actual={k:a[k] for k in a.files}
        tag=path.stem.split('_')[1]
        expected=morning(frames[tag],sorted(frames[tag].ticker.unique()),actual['s'])
        compare(actual,expected)
        queries.append(dict(file=path.name,origins=len(actual['s']),ready=int(actual['ready'].sum()),passed=True))
    result=dict(banks=report,queries=queries,passed=True)
    Path(__file__).with_name('input_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
