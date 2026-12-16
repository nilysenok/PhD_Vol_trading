"""836 metadata only: causal 2014 RV history and sparse capture availability."""
from pathlib import Path
from hashlib import sha256
from zoneinfo import ZoneInfo
import csv
import datetime as dt
import io
import json
import sys
import numpy as np
import pandas as pd
from .screen591 import ROOT,source
from . import pair591 as p

OUT=ROOT/'warm_836'
ARCHIVE=ROOT/'source_pit_835'


def states():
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
    return sorted(result,key=lambda r:r['capture_utc'])


def asof(versions,origin):
    eligible=[row for row in versions if row['local']<origin]
    return eligible[-1] if eligible else None


def history_ready(axis,quality,origin):
    ix=int(np.searchsorted(axis,origin))
    return bool(ix>=22 and quality[ix-22:ix].all())


def main():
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
