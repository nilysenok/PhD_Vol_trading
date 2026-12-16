"""Origin-key audit only: explicit date/ticker and metadata projection, no model imports."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DEV = Path('/Users/nilysenok/Developer')
S01 = DEV / 'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
LG = DEV / 'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/opora'
NAMES = ('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR',
         'MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
META = ['ticker','date','anchor','n_train','rannij','t_max','tp_max','shema','prichina']

def main():
    dates = pq.read_table(S01, columns=['date','ticker'], filters=[
        ('date','>=',datetime(2014,1,1)),('date','<',datetime(2019,1,1)),
        ('ticker','in',list(NAMES))]).to_pandas()
    assert not dates.duplicated(['date','ticker']).any()
    days = pd.DatetimeIndex(dates.date.unique()).sort_values()
    days = days[(days.year.isin([2015,2016,2018]))]
    grid = pd.MultiIndex.from_product([days,NAMES],names=['date','ticker']).to_frame(index=False)
    grid['personal_date_present'] = pd.MultiIndex.from_frame(grid[['date','ticker']]).isin(
        pd.MultiIndex.from_frame(dates[['date','ticker']]))
    normalized = grid.to_csv(index=False).encode()
    (HERE/'origin_grid.csv').write_bytes(normalized)
    summaries, details = [], []
    for variant in ('OPORA','OPORA_T2019'):
        for h in (1,5,22):
            d = pq.read_table(LG/f'{variant}_h{h}.parquet',columns=META,filters=[
                ('date','>=',datetime(2015,1,1)),('date','<',datetime(2019,1,1))]).to_pandas()
            d = d[d.date.dt.year.isin([2015,2016,2018])]
            assert not d.duplicated(['date','ticker']).any()
            q = grid.merge(d,on=['date','ticker'],how='left',validate='1:1',indicator=True)
            q['source_anchor_expected'] = q.date >= '2015-10-01'
            q['archive_status'] = 'NO_SOURCE_ANCHOR'
            anchored = q.source_anchor_expected
            q.loc[anchored & q._merge.eq('left_only'),'archive_status'] = 'EXPECTED_ANCHOR_KEY_MISSING_STOP'
            present = anchored & q._merge.eq('both')
            q.loc[present & q.prichina.eq('malo_par'),'archive_status'] = 'EXPLICIT_FIT_UNAVAILABLE'
            q.loc[present & q.n_train.ge(250) & q.prichina.eq(''),'archive_status'] = 'KNOWN_FIT_METADATA'
            unclassified = present & ~q.archive_status.isin(['EXPLICIT_FIT_UNAVAILABLE','KNOWN_FIT_METADATA'])
            q.loc[unclassified,'archive_status'] = 'UNEXPLAINED_METADATA_STOP'
            q['feature_clock_status'] = 'CURRENT_DATE_RV_J_NOT_PROVEN_BEFORE_BARS'
            q['variant'],q['h'] = variant,h
            q['quarter'] = q.date.dt.to_period('Q').astype(str)
            for quarter,g in q.groupby('quarter'):
                summaries.append(dict(variant=variant,h=h,quarter=quarter,
                    expected_union_grid=len(g),personal_dates=int(g.personal_date_present.sum()),
                    archive_keys=int(g._merge.eq('both').sum()),
                    known_fit_metadata=int(g.archive_status.eq('KNOWN_FIT_METADATA').sum()),
                    explicit_fit_unavailable=int(g.archive_status.eq('EXPLICIT_FIT_UNAVAILABLE').sum()),
                    no_anchor=int(g.archive_status.eq('NO_SOURCE_ANCHOR').sum()),
                    expected_anchor_key_missing_stop=int(g.archive_status.eq('EXPECTED_ANCHOR_KEY_MISSING_STOP').sum()),
                    unexplained_metadata_stop=int(g.archive_status.eq('UNEXPLAINED_METADATA_STOP').sum())))
            details.append(q[['variant','h','quarter','date','ticker','personal_date_present',
                'source_anchor_expected','archive_status','feature_clock_status']])
    sm = pd.DataFrame(summaries)
    sm.to_csv(HERE/'known_missing_table.csv',index=False)
    pd.concat(details,ignore_index=True).to_csv(HERE/'origin_key_status.csv',index=False)
    bad = sm.expected_anchor_key_missing_stop.sum()+sm.unexplained_metadata_stop.sum()
    result = dict(origin_date_columns_only=True,forecast_or_target_values_read=False,
        independent_grid_sha256=hashlib.sha256(normalized).hexdigest(),
        independent_grid_rows=len(grid),anchor_grid_missing_stop_count=int(bad),
        anchor_key_grid_pass=bool(bad==0),feature_clock_proven=False,
        exact_closed_early_identity=False,forecast_values_admitted=False,
        scope='2015Q1..2016_and_2018',source=S01.as_posix(),
        source_method='date/ticker only; union dates times fixed 17 tickers; no future target mask')
    (HERE/'origin_gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if bad:
        raise RuntimeError('STOP: expected anchor key or required fit metadata missing')

if __name__ == '__main__':
    main()
