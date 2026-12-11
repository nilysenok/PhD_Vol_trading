"""One bounded raw-unit observation; no returns, strategy or normalization."""
import argparse,hashlib,json,sys,traceback
from pathlib import Path
BASE=Path(__file__).resolve().parent
RESULT=Path('/tmp/trend43_precount/result/result.json')
EXPECTED='a506c35114ead4aa07c8bc9a20d9ce8e35ad3f9fa77f288709816b281a13913d'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat(path):
    s=Path(path).stat()
    return {'size':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns,'inode':s.st_ino,'device':s.st_dev}


def inspect():
    import pandas as pd
    import numpy as np
    assert sha(RESULT)==EXPECTED
    original=json.loads(RESULT.read_text())
    sber=next(x for x in original['coverage17'] if x['ticker']=='SBER')
    assert sber['missing_global_days']==0
    source=next(x['path'] for x in original['reads'] if 'ohlcv_hourly_full' in x['path'])
    before=stat(source);assert before==original['input_stat_after'][source]
    filters=[('datetime','>=',pd.Timestamp('2014-12-01')),
             ('datetime','<',pd.Timestamp('2015-02-01')),
             ('ticker','in',['IRAO','SBER'])]
    # Exactly ONE Arrow table read, with lower/upper/ticker filters before IO.
    h=pd.read_parquet(source,columns=['ticker','datetime','open','high','low','close'],filters=filters)
    assert set(h.ticker)=={'IRAO','SBER'} and not h.duplicated(['ticker','datetime']).any()
    assert h.datetime.notna().all() and (h.datetime>=pd.Timestamp('2014-12-01')).all() and (h.datetime<pd.Timestamp('2015-02-01')).all()
    irao=h[h.ticker=='IRAO'];p=irao[['open','high','low','close']].to_numpy(float)
    assert np.isfinite(p).all() and (p>0).all()
    assert ((irao.low<=irao[['open','close']].min(axis=1))&(irao.high>=irao[['open','close']].max(axis=1))).all()
    used=h[h.datetime.dt.hour.between(10,18)].sort_values(['ticker','datetime']).copy()
    used['day']=used.datetime.dt.normalize()
    calendar=pd.DatetimeIndex(sorted(used.loc[used.ticker=='SBER','day'].unique()))
    q=used[used.ticker=='IRAO'];days=pd.DatetimeIndex(sorted(q.day.unique()))
    assert len(calendar) and len(days) and days.isin(calendar).all()
    present=calendar.isin(days);valid=np.r_[False,present[1:]&present[:-1]]
    split=pd.Timestamp('2015-01-20');lo=q[q.day<split];hi=q[q.day>=split]
    def absolute(row):
        return {'datetime':str(row.datetime),'open':float(row.open),'high':float(row.high),'low':float(row.low),'close':float(row.close)}
    previous=absolute(lo.iloc[-1]) if len(lo) else None
    following=absolute(hi.iloc[0]) if len(hi) else None
    crosses=[]
    for i in np.flatnonzero(valid):
        if calendar[i-1]<split<=calendar[i]:crosses.append([str(calendar[i-1].date()),str(calendar[i].date())])
    endpoints=[{'day':str(day.date()),'IRAO_observed':bool(present[i]),'adjacent_interval_known':bool(valid[i])} for i,day in enumerate(calendar)]
    assert stat(source)==before and sha(RESULT)==EXPECTED
    return {'status':'DATA_ONLY_OBSERVATION_PENDING_PARENT_REVIEW','one_arrow_read':True,'models_executed':0,'returns_or_TR_computed':False,'normalization_applied':False,
            'source':source,'stat_before':before,'stat_after':stat(source),'filters':str(filters),'source_rows':len(h),
            'bounded_frame_sha256':hashlib.sha256(pd.util.hash_pandas_object(h,index=True).values.tobytes()).hexdigest(),
            'calendar_control':'SBER timestamp only; parent coverage confirms zero missing global days',
            'known_metadata_boundary':'2015-01-20','last_IRAO_before':previous,'first_IRAO_after':following,
            'IRAO_observed_days':[str(d.date()) for d in days],'missing_global_days':[str(d.date()) for d in calendar[~present]],
            'global_presence_and_interval_known':endpoints,'valid_cross_split_intervals':crosses,'no_cross_split_known_interval':not crosses,
            'limitation':'No unit correction or new source certificate inferred; parent must decide safety from exact absolute prices/presence. No automatic smoke.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--go',action='store_true');p.add_argument('--manifest-sha');a=p.parse_args()
    if not a.go:raise SystemExit('Await parent GO; no data read')
    assert a.manifest_sha==sha(BASE/'MANIFEST.json')
    manifest=json.loads((BASE/'MANIFEST.json').read_text())
    for path,digest in manifest['frozen'].items():assert sha(path)==digest
    sys.dont_write_bytecode=True;out=BASE/'result';out.mkdir(exist_ok=False)
    result={}
    try:result=inspect()
    except BaseException:
        result={'status':'BLOCKED','traceback':traceback.format_exc()};raise
    finally:
        for path,digest in manifest['frozen'].items():assert sha(path)==digest
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
