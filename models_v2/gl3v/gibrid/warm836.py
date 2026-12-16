"""836 metadata only: causal 2014 RV history and sparse capture availability."""
from pathlib import Path
from hashlib import sha256
from zoneinfo import ZoneInfo
import csv
import datetime as dt
import io
import json
import sys
from functools import lru_cache
from types import MappingProxyType
import numpy as np
import pandas as pd
from .screen591 import ROOT,source
from . import pair591 as p
from .queue746 import trainmask

OUT=ROOT/'warm_836'
ARCHIVE=ROOT/'source_pit_835'


@lru_cache(maxsize=1)
def _versions():
    result=[]
    for item in json.loads((ARCHIVE/'versions.json').read_text()):
        body=(ARCHIVE/item['file']).read_bytes()
        assert sha256(body).hexdigest()==item['sha256']
        lines=body.decode('utf-8-sig').splitlines()
        header=next(j for j,line in enumerate(lines) if line.strip().lower().replace(' ','')=='date,vvix')
        values={}
        for row in csv.reader(lines[header+1:]):
            if not row or not row[0].strip() or not row[1].strip():continue
            date=dt.datetime.strptime(row[0].strip(),'%m/%d/%Y').date()
            value=float(row[1]);assert np.isfinite(value) and value>0
            values[date]=value
        last=max(values)
        stamp=dt.datetime.strptime(item['capture_utc'],'%Y%m%d%H%M%S').replace(tzinfo=dt.timezone.utc)
        local=stamp.astimezone(ZoneInfo('Europe/Moscow')).date()
        assert last.isoformat()==item['last']
        result.append(dict(capture_utc=item['capture_utc'],local=local,last=last,level=values[last],sha256=item['sha256']))
    return tuple(MappingProxyType(row) for row in sorted(result,key=lambda r:r['capture_utc']))


def asof(versions,origin):
    eligible=[row for row in versions if row['local']<origin]
    return eligible[-1] if eligible else None


def states(origins=None):
    """Last captured positive state; no origins retains metadata API."""
    versions=_versions()
    if origins is None:return [dict(row) for row in versions]
    s=np.asarray(origins,dtype='datetime64[D]').reshape(-1)
    n=len(s)
    out=dict(source_known=np.zeros(n,bool),source_level=np.full(n,np.nan),
             source_row_age_days=np.full(n,np.nan),source_capture_utc=np.full(n,'',dtype='U14'),
             source_capture_local_date=np.full(n,np.datetime64('NaT','D')),
             source_last_row=np.full(n,np.datetime64('NaT','D')),source_sha256=np.full(n,'',dtype='U64'))
    for i,day in enumerate(s):
        origin=dt.date.fromisoformat(str(day));row=asof(versions,origin)
        if row is None:continue
        out['source_known'][i]=True;out['source_level'][i]=row['level']
        out['source_row_age_days'][i]=(origin-row['last']).days
        out['source_capture_utc'][i]=row['capture_utc']
        out['source_capture_local_date'][i]=np.datetime64(row['local'])
        out['source_last_row'][i]=np.datetime64(row['last'])
        out['source_sha256'][i]=row['sha256']
    known=out['source_known']
    out['q']=np.full(n,np.nan)
    out['q'][known]=np.tanh(np.log(out['source_level'][known]/100.))
    elapsed=(s-np.datetime64('2014-01-01')).astype(float)
    out['c']=np.column_stack((out['source_row_age_days']/365,elapsed/(5*365.25),
                              np.sin(2*np.pi*elapsed/365.25),np.cos(2*np.pi*elapsed/365.25)))
    assert (out['source_capture_local_date'][known]<s[known]).all()
    return out


def _frame(tag,cut=None):
    yr={'full':2016,'T2019':2018}[tag]
    frame=source(f'{yr}-12-31')
    names=np.array(sorted(frame.ticker.unique()))
    if cut is not None:
        boundary=np.datetime64(cut,'D')
        if boundary>np.datetime64(f'{yr+1}-01-01'):raise ValueError('development cut only')
        frame=frame[frame.date<pd.Timestamp(boundary)]
    return frame,names


def _query(frame,names,origins):
    s=np.asarray(origins,dtype='datetime64[D]').reshape(-1)
    n=len(s);B=np.full((n,17),np.nan);path=np.full((n,17,22),np.nan)
    ready=np.zeros((n,17),bool);present=np.zeros_like(ready)
    first=np.full((n,17),np.datetime64('NaT','D'));last=first.copy()
    for j,name in enumerate(names):
        own=frame[frame.ticker==name]
        axis=own.date.to_numpy('datetime64[D]');rv=own.rv.to_numpy(float)
        valid=np.isfinite(rv)&(rv>0)&~((name=='IRAO')&(axis==np.datetime64('2015-01-20')))
        stops=axis.searchsorted(s)
        for k,stop in enumerate(stops):
            present[k,j]=stop<len(axis) and axis[stop]==s[k]
            prior=valid[:stop]
            if prior.any():B[k,j]=rv[:stop][prior].mean()
            if stop<22 or not valid[stop-22:stop].all():continue
            path[k,j]=rv[stop-22:stop];B[k,j]=path[k,j].mean()
            ready[k,j]=True;first[k,j]=axis[stop-22];last[k,j]=axis[stop-1]
            assert first[k,j]<=last[k,j]<s[k]
    normalized=np.divide(np.sqrt(22)*path,path.sum(2)[:,:,None],
                         out=np.full_like(path,np.nan),where=ready[:,:,None])
    out=dict(names=names,s=s,B=B,raw_path=path,a=normalized,ready=ready,
             origin_recorded=present,history_first=first,history_last=last)
    out.update(states(s))
    return out


def query(tag,origins,frame=None):
    """Morning inputs only. origin_recorded is diagnostic, never an H gate."""
    full,names=_frame(tag)
    return _query(full if frame is None else frame,names,origins)


def bank(tag,cut):
    """Expanding joint bank, all targets and paths physically before cut."""
    cut=np.datetime64(cut,'D');frame,names=_frame(tag,cut)
    s=np.unique(frame.date.to_numpy('datetime64[D]'))
    s=s[s>=np.datetime64('2014-07-11')]
    data=_query(frame,names,s)
    Y=np.empty((len(s),17,3));v=np.empty((len(s),17,3),dtype='datetime64[D]')
    for z,h in enumerate((1,5,22)):
        if len(s):Y[:,:,z],v[:,:,z]=p.labels(frame,s,names,h)
    quality=np.ones((len(s),17,3),bool)
    for z in range(3):quality[:,:,z]=np.isfinite(Y[:,:,z])&trainmask(names,Y[:,:,z],v[:,:,z])
    present=data['origin_recorded'].all(1);ready=data['ready'].all(1)
    targets=quality.all((1,2))
    mature=((v<cut)&~np.isnat(v)).all((1,2))
    order=((s[:,None]<v[:,:,0])&(v[:,:,0]<v[:,:,1])&(v[:,:,1]<v[:,:,2])).all(1)
    keep=present&ready&data['source_known']&targets&mature&order
    reasons=[]
    for j in range(len(s)):
        flags=[label for label,flag in [('origin_absent',present[j]),('past22_unknown',ready[j]),
            ('source_unknown',data['source_known'][j]),('target_quality',targets[j]),
            ('target_not_mature',mature[j]),('horizon_order',order[j])] if not flag]
        reasons.append('|'.join(flags) if flags else 'ACCEPT')
    out={key:(value if key=='names' else value[keep]) for key,value in data.items()}
    out.update(Y=Y[keep],v=v[keep],candidate_s=s,candidate_mask=keep,
               candidate_reason=np.asarray(reasons,dtype='U160'),cut=cut)
    assert (out['v']<cut).all()
    digest=sha256(json.dumps(dict(tag=tag,cut=str(cut)),sort_keys=True).encode())
    for key in sorted(out):
        arr=np.asarray(out[key]);digest.update(key.encode());digest.update(arr.dtype.str.encode())
        digest.update(str(arr.shape).encode());digest.update(arr.tobytes(order='C'))
    out['bank_hash']=digest.hexdigest()
    return out


def save_bank(tag,cut,check=False):
    """Deterministic evidence in this helper's owned directory only."""
    data=bank(tag,cut);buffer=io.BytesIO()
    np.savez_compressed(buffer,**{key:np.asarray(value) for key,value in data.items()})
    payload=buffer.getvalue();name=f'bank_{tag}_{np.datetime64(cut,"D")}'
    manifest=dict(tag=tag,cut=str(np.datetime64(cut,'D')),bank_hash=data['bank_hash'],
                  npz_sha256=sha256(payload).hexdigest(),fields={})
    for key,value in sorted(data.items()):
        a=np.asarray(value)
        manifest['fields'][key]=dict(shape=list(a.shape),dtype=a.dtype.str,sha256=sha256(a.tobytes()).hexdigest())
    OUT.mkdir(exist_ok=True)
    files={OUT/(name+'.npz'):payload,OUT/(name+'.json'):(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()}
    for path,contents in files.items():
        if check:assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:f.write(contents)
    return manifest


def history_ready(axis,quality,origin):
    ix=int(np.searchsorted(axis,origin))
    return bool(ix>=22 and quality[ix-22:ix].all())


def main():
    if '--bank' in sys.argv:
        i=sys.argv.index('--bank')
        tag,cut=sys.argv[i+1:i+3]
        manifest=save_bank(tag,cut,check='--check' in sys.argv)
        print('PASS bank field manifest',manifest['bank_hash'])
        return
    # This stage exports availability, target dates and quality booleans only.
    # It does not fit nuisances, form Y/B targets or calculate forecast losses.
    frame=source('2016-12-31')
    frame=frame[frame.date<pd.Timestamp('2015-01-01')]
    names=sorted(frame.ticker.unique())
    origins=np.unique(frame.date.to_numpy('datetime64[D]'))
    versions=states();records=[];first=[]
    axes=[];quality=[]
    for name in names:
        own=frame[frame.ticker==name]
        axes.append(own.date.to_numpy('datetime64[D]'))
        quality.append(np.isfinite(own.rv.to_numpy())&(own.rv.to_numpy()>0))
    # The first day cannot have any strictly earlier RV. It remains in metadata.
    for day in origins:
        origin=dt.date.fromisoformat(str(day));state=asof(versions,origin)
        for j,name in enumerate(names):
            axis=axes[j];ix=int(axis.searchsorted(day))
            ready=history_ready(axis,quality[j],day)
            present=ix<len(axis) and axis[ix]==day
            row=dict(origin=str(day),ticker=name,history_ready=int(ready),origin_recorded=int(present),
                     known=int(state is not None),capture_utc=state['capture_utc'] if state else '',
                     capture_local_date=state['local'].isoformat() if state else '',
                     last_row=state['last'].isoformat() if state else '',level=state['level'] if state else '',
                     row_age_days=(origin-state['last']).days if state else '',sha256=state['sha256'] if state else '')
            maturity=[]
            for h in (1,5,22):
                available=present and ix+h<len(axis)
                valid=available and quality[j][ix+h]
                target=axis[ix+h] if available else np.datetime64('NaT','D')
                assert np.isnat(target) or target>day
                row['v'+str(h)]=str(target)
                row['valid'+str(h)]=int(valid)
                maturity.append(valid and target<np.datetime64('2015-01-01'))
            row['mature_all_h']=int(all(maturity))
            records.append(row)
        first.append(dict(origin=str(day),ready17=int(all(r['history_ready'] for r in records[-17:])),
                          train17=int(all(r['history_ready'] and r['mature_all_h'] for r in records[-17:]))))
    table=pd.DataFrame(records);daily=pd.DataFrame(first)
    summary=[]
    for name,group in table.groupby('ticker',sort=True):
        ready=group.history_ready.eq(1)
        train=ready&group.mature_all_h.eq(1)
        summary.append(dict(ticker=name,first_ready=group.loc[ready,'origin'].min(),ready_origins=int(ready.sum()),
                            mature_origins=int(train.sum()),mature_captures=group.loc[train,'capture_utc'].nunique()))
    joint=daily[daily.train17.eq(1)].origin
    captures=table[(table.ticker==names[0])&table.origin.isin(joint)].groupby(['capture_utc','level']).agg(
        origins=('origin','size'),first=('origin','min'),last=('origin','max')).reset_index()
    rank_rows=[]
    one=table[table.ticker==names[0]].set_index('origin')
    for label,dates in [('ready17',daily[daily.ready17.eq(1)].origin),('mature17',joint),
                        ('mature17_from_August',joint[joint>='2014-08-01'])]:
        selected=one.loc[list(dates)]
        age=selected.row_age_days.to_numpy(float)
        elapsed=np.array([(dt.date.fromisoformat(d)-dt.date(2014,1,1)).days for d in selected.index],float)
        control=np.column_stack((np.ones(len(selected)),age/365,elapsed/(5*365.25),
                                 np.sin(2*np.pi*elapsed/365.25),np.cos(2*np.pi*elapsed/365.25)))
        q=np.tanh(np.log(selected.level.to_numpy(float)/100))
        extended=np.column_stack((control,q))
        def rank(a):
            singular=np.linalg.svd(a,compute_uv=False)
            return int((singular>1e-12*singular[0]).sum()),float(singular[-1])
        r0,sv0=rank(control);r1,sv1=rank(extended)
        rank_rows.append(dict(scope=label,origins=len(selected),captures=selected.capture_utc.nunique(),
                              rank_control=r0,rank_with_vvix=r1,smallest_control=sv0,smallest_with_vvix=sv1))
    OUT.mkdir(exist_ok=True)
    for label,value in [('availability',table),('daily',daily),('summary',pd.DataFrame(summary)),('joint_captures',captures),('rank',pd.DataFrame(rank_rows))]:
        path=OUT/(label+'.csv');contents=value.to_csv(index=False).encode()
        if '--check' in sys.argv:
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:f.write(contents)
    print(pd.DataFrame(summary).to_string(index=False))
    print('joint first ready:',daily.loc[daily.ready17.eq(1),'origin'].min())
    print('joint mature captures:',captures.to_string(index=False))


if __name__=='__main__':main()
