"""Independent 2014 source/calendar availability and exact-span check; no fits."""
from pathlib import Path
from hashlib import sha256
from zoneinfo import ZoneInfo
import io,json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.screen591 import source

BASE=Path(__file__).resolve().parents[1]


def versions():
    result=[]
    for meta in json.loads((BASE/'source_pit_835/versions.json').read_text()):
        raw=(BASE/'source_pit_835'/meta['file']).read_bytes()
        assert sha256(raw).hexdigest()==meta['sha256']
        lines=raw.decode('utf-8-sig').splitlines()
        header=next(j for j,line in enumerate(lines) if line.replace(' ','').lower()=='date,vvix')
        table=pd.read_csv(io.StringIO('\n'.join(lines[header:])),dtype=str,keep_default_na=False)
        table.columns=[name.strip().lower() for name in table.columns]
        value=pd.to_numeric(table.vvix,errors='coerce')
        eligible=value.notna()&(value>0)
        date=pd.to_datetime(table.date,format='%m/%d/%Y')
        last=date[eligible].idxmax()
        stamp=pd.to_datetime(meta['capture_utc'],format='%Y%m%d%H%M%S',utc=True)
        result.append(dict(capture_utc=meta['capture_utc'],local=stamp.tz_convert(ZoneInfo('Europe/Moscow')).date(),last=date[last].date(),level=float(value[last]),sha256=meta['sha256']))
    return sorted(result,key=lambda r:r['capture_utc'])


def main():
    frame=source('2016-12-31');frame=frame[frame.date<pd.Timestamp('2015-01-01')]
    names=sorted(frame.ticker.unique());origins=np.unique(frame.date.to_numpy(dtype='datetime64[D]'))
    states=versions();records=[];daily=[]
    for day in origins:
        date=pd.Timestamp(day).date();available=[state for state in states if state['local']<date]
        state=available[-1] if available else None
        current=[]
        for name in names:
            own=frame.loc[frame.ticker==name].sort_values('date');axis=own.date.to_numpy(dtype='datetime64[D]');rv=own.rv.to_numpy()
            position=int(np.searchsorted(axis,day));past=rv[max(0,position-22):position]
            ready=len(past)==22 and np.isfinite(past).all() and (past>0).all()
            present=position<len(axis) and axis[position]==day
            row=dict(origin=str(day),ticker=name,history_ready=int(ready),origin_recorded=int(present),known=int(state is not None),capture_utc=state['capture_utc'] if state else '',capture_local_date=state['local'].isoformat() if state else '',last_row=state['last'].isoformat() if state else '',level=state['level'] if state else '',row_age_days=(date-state['last']).days if state else '',sha256=state['sha256'] if state else '')
            mature=True
            for h in (1,5,22):
                defined=present and position+h<len(axis)
                v=axis[position+h] if defined else np.datetime64('NaT')
                valid=defined and np.isfinite(rv[position+h]) and rv[position+h]>0
                row['v'+str(h)]=str(v);row['valid'+str(h)]=int(valid)
                mature&=valid and v<np.datetime64('2015-01-01')
            row['mature_all_h']=int(mature);records.append(row);current.append(row)
        daily.append(dict(origin=str(day),ready17=int(all(row['history_ready'] for row in current)),train17=int(all(row['history_ready'] and row['mature_all_h'] for row in current))))
    availability=pd.DataFrame(records);days=pd.DataFrame(daily)
    for name,value in [('availability',availability),('daily',days)]:
        ref=pd.read_csv(BASE/f'warm_836/{name}.csv',dtype={'capture_utc':str},keep_default_na=False)
        pd.testing.assert_frame_equal(value[ref.columns],ref,atol=1e-12,rtol=1e-12,check_dtype=False)
    one=availability[availability.ticker==names[0]].set_index('origin');ranks=[]
    sets=[('ready17',days.loc[days.ready17.eq(1),'origin']),('mature17',days.loc[days.train17.eq(1),'origin'])]
    sets.append(('mature17_from_August',sets[1][1][sets[1][1]>='2014-08-01']))
    for label,selected in sets:
        a=one.loc[list(selected)];age=a.row_age_days.to_numpy(float)
        elapsed=(pd.to_datetime(a.index)-pd.Timestamp('2014-01-01')).days.to_numpy(float)
        control=np.column_stack([np.ones(len(a)),age/365,elapsed/(5*365.25),np.sin(2*np.pi*elapsed/365.25),np.cos(2*np.pi*elapsed/365.25)])
        q=np.tanh(np.log(a.level.to_numpy(float)/100));extended=np.column_stack([control,q])
        s0=np.linalg.svd(control,compute_uv=False);s1=np.linalg.svd(extended,compute_uv=False)
        rank0=int(np.sum(s0>s0[0]*1e-12));rank1=int(np.sum(s1>s1[0]*1e-12))
        residual=q-control@np.linalg.lstsq(control,q,rcond=1e-12)[0]
        if label.endswith('August'):
            # With exactly two last-row dates, q is an affine function of elapsed-age.
            lastdate=elapsed-age;unique=np.unique(lastdate)
            assert len(unique)==2
            levels=[q[np.flatnonzero(lastdate==d)[0]] for d in unique]
            slope=(levels[1]-levels[0])/(unique[1]-unique[0]);intercept=levels[0]-slope*unique[0]
            np.testing.assert_allclose(q,intercept+slope*(elapsed-age),atol=1e-13)
        ranks.append(dict(scope=label,origins=len(a),captures=a.capture_utc.nunique(),rank_control=rank0,rank_with_vvix=rank1,smallest_control=float(s0[-1]),smallest_with_vvix=float(s1[-1])))
    own=pd.DataFrame(ranks);ref=pd.read_csv(BASE/'warm_836/rank.csv')
    pd.testing.assert_frame_equal(own[ref.columns],ref,atol=1e-11,rtol=1e-11,check_dtype=False)
    report=dict(availability=len(records),daily=len(days),rank=ranks,passed=True,no_target_ratio_or_forecast_fit=True)
    Path(__file__).with_name('metadata_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
