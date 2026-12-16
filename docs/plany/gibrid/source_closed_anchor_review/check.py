"""Independent opaque-hash/footer/allowed-metadata review; no forecast values."""
from pathlib import Path
from datetime import datetime
import hashlib,json
import pandas as pd
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'source_closed_anchor';OUT=Path(__file__).resolve().parent
COLS=['ticker','date','anchor','n_train','rannij','t_max','tp_max','shema','prichina']


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    evidence=json.loads((SRC/'metadata_evidence.json').read_text())
    summaries=[]
    assert len(evidence['files'])==6
    for record in evidence['files']:
        path=Path(record['path']);assert digest(path)==record['sha256']
        schema=pq.read_schema(path);assert set(COLS)<=set(schema.names)
        # Explicit projection and pre-2019 predicate; no forecast/target column.
        frame=pq.read_table(path,columns=COLS,filters=[('date','<',datetime(2019,1,1))]).to_pandas()
        assert list(frame)==COLS and frame.date.max()<pd.Timestamp('2019-01-01')
        known=frame[frame.n_train>0]
        assert known[['anchor','t_max','tp_max']].notna().all().all()
        assert (known.n_train>=250).all()
        assert (known.t_max<known.date).all() and (known.tp_max<known.date).all()
        assert (known.prichina=='').all()
        early=known[known.date<pd.Timestamp('2017-01-01')]
        assert early.date.min()>=pd.Timestamp('2015-10-01')
        assert (early.rannij==1).all()
        assert (early.anchor==early.date.dt.to_period('Q').dt.start_time).all()
        assert (early.tp_max<early.anchor).all()
        for item in record['metadata_only_intervals']:
            part=frame[(frame.date>=item['from'])&(frame.date<item['before'])]
            fit=part[part.n_train>0]
            assert len(part)==item['rows'] and len(fit)==item['with_fit_metadata']
            assert fit.ticker.nunique()==item['tickers']
        summaries.append(dict(file=path.name,metadata_rows=len(frame),
                              earliest_fit_metadata=str(known.date.min().date()),
                              year2016_fit_rows=int(((known.date>='2016-01-01')&(known.date<'2017-01-01')).sum()),
                              quarter_clock_before2017=True,fit_clock_violations=0))
    footers=[]
    for record in evidence['closed_harj_footer']:
        path=Path(record['path']);assert digest(path)==record['sha256']
        pf=pq.ParquetFile(path);column=pf.schema_arrow.names.index('date')
        ranges=[]
        for group in range(pf.num_row_groups):
            stats=pf.metadata.row_group(group).column(column).statistics
            ranges.append([str(stats.min),str(stats.max)])
        assert ranges==record['date_ranges'] and pf.metadata.num_rows==record['rows']
        assert min(a for a,b in ranges).startswith('2017-01-03')
        footers.append(dict(file=path.name,date_ranges=ranges))
    for record in evidence['primary_code_and_contract']:
        assert digest(Path(record['path']))==record['sha256']
    result=dict(metadata_candidate_confirmed=True,
                source_only_scope='identified opaque artifact and causal fit metadata on existing rows',
                exact_closed_early_identity=False,forecast_values_admitted=False,
                ex_ante_query_universe_proven=False,
                target_conditioned_grid_found='build._rows requires finite raw target and nonmissing tp',
                forecast_values_read=False,target_values_read=False,fit_imported=False,
                summaries=summaries,closed_date_footers=footers,
                evidence_sha256=digest(SRC/'metadata_evidence.json'))
    (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: metadata candidate confirmed; exact-closed identity/query universe/forecast admission remain unproven')

if __name__=='__main__':main()
