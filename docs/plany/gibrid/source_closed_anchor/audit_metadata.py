"""Static source audit only; never imports model fit or reads forecast/target values."""
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DEV = Path('/Users/nilysenok/Developer')
LG = DEV / 'PhD_Vol_trading_gl3v_lgbm'
HJ = DEV / 'PhD_Vol_trading_gl3v_harj'
COLS = ['ticker', 'date', 'anchor', 'n_train', 'rannij', 't_max',
        'tp_max', 'shema', 'prichina']

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    out = {'forecast_values_read': False, 'target_values_read': False,
           'fit_executed': False, 'allowed_columns': COLS, 'files': []}
    for variant in ('OPORA', 'OPORA_T2019'):
        for horizon in (1, 5, 22):
            p = LG / f'data/regen/gl3v_lgbm/nh/opora/{variant}_h{horizon}.parquet'
            pf = pq.ParquetFile(p)
            assert set(COLS) <= set(pf.schema_arrow.names)
            df = pq.read_table(p, columns=COLS,
                              filters=[('date', '<', __import__('datetime').datetime(2019, 1, 1))]).to_pandas()
            rec = {'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size,
                   'schema': pf.schema_arrow.names, 'metadata_rows': pf.metadata.num_rows,
                   'metadata_only_intervals': []}
            for lo, hi in [('2014-01-01', '2015-10-01'),
                           ('2015-10-01', '2016-01-01'),
                           ('2016-01-01', '2017-01-01'),
                           ('2018-01-01', '2019-01-01')]:
                d = df[(df.date >= lo) & (df.date < hi)]
                # Native generator uses empty prichina for known rows.
                known = d[d.n_train > 0]
                rec['metadata_only_intervals'].append({
                    'from': lo, 'before': hi, 'rows': len(d),
                    'availability_reasons': d.prichina.value_counts(dropna=False).to_dict(),
                    'with_fit_metadata': len(known), 'tickers': int(known.ticker.nunique()),
                    'anchors': sorted(str(v.date()) for v in known.anchor.dropna().unique()),
                    't_max': str(known.t_max.max()), 'tp_max': str(known.tp_max.max()),
                    'fit_date_violation_count': int(((known.t_max >= known.date) | (known.tp_max >= known.date)).sum()),
                    'rannij': sorted(int(v) for v in known.rannij.unique()),
                    'shema': sorted(str(v) for v in known.shema.unique())})
            out['files'].append(rec)
    out['closed_harj_footer'] = []
    for h in (1, 5, 22):
        p = HJ / f'docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{h}.parquet'
        pf = pq.ParquetFile(p)
        idx = pf.schema_arrow.names.index('date')
        ranges = []
        for g in range(pf.num_row_groups):
            st = pf.metadata.row_group(g).column(idx).statistics
            ranges.append([str(st.min), str(st.max)])
        out['closed_harj_footer'].append({'path': str(p), 'sha256': sha(p),
                                        'rows': pf.metadata.num_rows, 'date_ranges': ranges})
    paths = [LG / f'models_v2/gl3v/lgbm_nh/{n}.py' for n in ('anchors', 'build', 'har', 'pit', 'zapis')]
    paths += [HJ / 'models_v2/gl3v/harj_centr/ct_dvizhok.py',
              HJ / 'models_v2/gl3v/harj_pod/pd_dvizhok.py',
              LG / 'docs/plany/lgbm/nh/opora/KAK_SDELANO.md']
    out['primary_code_and_contract'] = [{'path': str(p), 'sha256': sha(p)} for p in paths]
    (HERE / 'metadata_evidence.json').write_text(json.dumps(out, ensure_ascii=False, default=str) + '\n')
    print('PASS: six opaque archives hashed, metadata columns only, no fit/forecast/target values')

if __name__ == '__main__':
    main()
