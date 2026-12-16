"""Independent union-origin/key metadata audit; no RV/forecast/target projection."""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json
import pandas as pd
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'source_closed_anchor';OUT=Path(__file__).resolve().parent
DEV=Path('/Users/nilysenok/Developer')
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
COLS=['ticker','date','anchor','n_train','rannij','t_max','tp_max','shema','prichina']


def main():
    p=DEV/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
    calendar=pq.read_table(p,columns=['date','ticker'],filters=[('date','>=',datetime(2014,1,1)),('date','<',datetime(2019,1,1))]).to_pandas()
    calendar=calendar[calendar.ticker.isin(NAMES)]
    assert not calendar.duplicated(['date','ticker']).any()
    dates=sorted(d for d in calendar.date.unique() if pd.Timestamp(d).year in (2015,2016,2018))
    personal=set(zip(calendar.date,calendar.ticker))
    grid=[(pd.Timestamp(day),name) for day in dates for name in NAMES]
    assert len(grid)==12852
    with (SRC/'origin_grid.csv').open() as f:saved=list(csv.DictReader(f))
    assert len(saved)==len(grid)
    for (day,name),record in zip(grid,saved):
        assert record['date']==str(day.date()) and record['ticker']==name
        assert (record['personal_date_present']=='True')==((day,name) in personal)
    details=[];summaries=[]
    for variant in ('OPORA','OPORA_T2019'):
        for h in (1,5,22):
            path=DEV/f'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/opora/{variant}_h{h}.parquet'
            data=pq.read_table(path,columns=COLS,filters=[('date','>=',datetime(2015,1,1)),('date','<',datetime(2019,1,1))]).to_pandas()
            assert not data.duplicated(['date','ticker']).any()
            lookup={(r['date'],r['ticker']):r for r in data.to_dict('records')}
            groups={}
            for day,name in grid:
                row=lookup.get((day,name));anchored=day>=pd.Timestamp('2015-10-01')
                if not anchored:status='NO_SOURCE_ANCHOR'
                elif row is None:status='EXPECTED_ANCHOR_KEY_MISSING_STOP'
                elif row['prichina']=='malo_par':status='EXPLICIT_FIT_UNAVAILABLE'
                elif row['prichina']=='' and row['n_train']>=250:status='KNOWN_FIT_METADATA'
                else:status='UNEXPLAINED_METADATA_STOP'
                assert not status.endswith('STOP'),(variant,h,str(day.date()),name,status)
                quarter=f'{day.year}Q{(day.month-1)//3+1}'
                record=dict(variant=variant,h=h,quarter=quarter,date=str(day.date()),ticker=name,
                            personal_date_present=(day,name) in personal,source_anchor_expected=anchored,
                            archive_status=status,feature_clock_status='CURRENT_DATE_RV_J_NOT_PROVEN_BEFORE_BARS')
                details.append(record);groups.setdefault(quarter,[]).append((record,row is not None))
            for quarter,g in sorted(groups.items()):
                summaries.append(dict(variant=variant,h=h,quarter=quarter,expected_union_grid=len(g),
                                      personal_dates=sum(r['personal_date_present'] for r,present in g),
                                      archive_keys=sum(present for r,present in g),
                                      known_fit_metadata=sum(r['archive_status']=='KNOWN_FIT_METADATA' for r,present in g),
                                      explicit_fit_unavailable=sum(r['archive_status']=='EXPLICIT_FIT_UNAVAILABLE' for r,present in g),
                                      no_anchor=sum(r['archive_status']=='NO_SOURCE_ANCHOR' for r,present in g),
                                      expected_anchor_key_missing_stop=0,unexplained_metadata_stop=0))
    with (SRC/'origin_key_status.csv').open() as f:actual=list(csv.DictReader(f))
    assert len(actual)==len(details)
    for a,b in zip(actual,details):
        for k,v in b.items():assert a[k]==str(v),(k,a[k],v)
    with (SRC/'known_missing_table.csv').open() as f:actual=list(csv.DictReader(f))
    assert len(actual)==len(summaries)==72
    for a,b in zip(actual,summaries):
        for k,v in b.items():assert a[k]==str(v),(k,a[k],v)
    gate=json.loads((SRC/'origin_gate.json').read_text())
    assert hashlib.sha256((SRC/'origin_grid.csv').read_bytes()).hexdigest()==gate['independent_grid_sha256']
    assert gate['anchor_key_grid_pass'] and gate['forecast_values_admitted'] is False
    result=dict(origin_key_grid_pass=True,independent_grid_rows=len(grid),key_status_rows=len(details),summary_rows=len(summaries),
                missing_after_anchor=0,forecast_values_read=False,target_values_read=False,
                feature_clock_proven=False,exact_closed_early_identity=False,forecast_values_admitted=False,
                blocker='current-date RV/J features not shown available before bars at morning origin')
    (OUT/'origin_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
