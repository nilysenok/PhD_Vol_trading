"""Independent26 exact metadata projections. No project imports or numerical payload."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import pyarrow.parquet as pq
import pyarrow.csv as pc
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];SRC=HERE.parent/'source_closed_forward';UP=REPO.parent
ALLOWED={'ticker','stock','date','tp','step','rol','h','horizon','versiya'}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def exact_paths():
    paths=[]
    for h in (1,5,22):
        for branch in ('full','T2019'):
            suffix='' if branch=='full' else '_T2019'
            paths.append(UP/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady'/f'HARJ_K14.L6250.J5-6-8-10-12.W62.U125{suffix}_h{h}.parquet')
            for version,prefix in [('x026','XGB_X026'),('x032','XGB_BAZA')]:
                paths.append(UP/f'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_{version}'/f'{prefix}{suffix}_h{h}.parquet')
            for key in (('h22','h22k1') if h==22 else (f'h{h}',)):
                paths.append(UP/'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady'/f'LGBM_NH_{branch}_{key}.parquet')
    return paths


def verify():
    m=json.loads((SRC/'metadata_v2.json').read_text());contract=json.loads((SRC/'ADAPTER_CONTRACT.json').read_text())
    assert m['forecast_target_metrics_read'] is False and m['numerical_payload_columns_read']==[]
    for key in ('actual_final_read_allowed','qualified_six_of_six','closed_refit_allowed'):assert contract[key] is False
    assert contract['payload_columns_read']==[] and contract['candidate'] is None
    assert contract['status']=='METADATA_DOMAIN_DEFINED_CAUSAL_ADMISSION_PENDING'
    expected=exact_paths();assert len(expected)==26
    assert set(map(str,expected))=={r['path'] for r in m['files']}=={r['path'] for r in contract['files']}
    mapped={};code=[]
    for rec in m['files']:
        p=Path(rec['path']);schema=pq.read_schema(p);footer=pq.read_metadata(p)
        cols=[name for name in schema.names if name in ALLOWED]
        assert cols==rec['projected_columns'] and {'date','tp'}<=set(cols)
        assert {field.name:str(field.type) for field in schema}==rec['schema']
        assert (footer.num_rows,footer.num_row_groups)==(rec['footer_rows'],rec['row_groups'])
        assert sha(p)==rec['sha256'] and p.stat().st_size==rec['bytes']
        start,end=('2019-01-01','2020-01-01') if rec['branch']=='T2019' else ('2017-01-01','2026-01-01')
        values=pq.read_table(p,columns=cols,filters=[('date','>=',datetime.fromisoformat(start)),('date','<',datetime.fromisoformat(end))]).to_pydict()
        assert len(values['date'])==rec['projected_rows']
        for key in cols:
            known=[str(v) for v in values[key] if v is not None]
            got=dict(nulls=len(values[key])-len(known),minimum=min(known) if known else None,maximum=max(known) if known else None)
            if key not in ('date','tp'):got['unique']=sorted(set(known))
            assert got==rec[key],(p.name,key)
        ticker='ticker' if 'ticker' in values else 'stock'
        keys=list(zip(values[ticker],values['date']));targets=list(zip(values[ticker],values['date'],values['tp']))
        assert len(keys)==len(set(keys)) and rec['duplicate_ticker_origin']==0
        for key,rows in [('metadata_key_sha256',keys),('metadata_target_key_sha256',targets)]:
            got=hashlib.sha256('\n'.join(sorted('|'.join(map(str,row)) for row in rows)).encode()).hexdigest()
            assert got==rec[key]
        assert len(set(values[ticker]))==17
        if rec['branch']=='T2019':assert set(map(str,values['rol']))=={'test2019'} and set(map(str,values['step']))=={'2019'}
        mapped[(rec['component'],rec['branch'],rec['h'])]=(rec,dict(zip(keys,values['tp'])))
    for branch in ('full','T2019'):
        for h in (1,5,22):
            r,base=mapped[('harj',branch,h)]
            for name in ('xgb_x026','xgb_x032'):
                rr,current=mapped[(name,branch,h)];assert current==base
            assert mapped[('xgb_x026',branch,h)][0]['sha256']==mapped[('xgb_x032',branch,h)][0]['sha256']
            for name in ((f'lgbm_h{h}',) if h!=22 else ('lgbm_h22','lgbm_h22k1')):
                _,current=mapped[(name,branch,h)]
                assert not current.keys()-base.keys()
                assert all(current[k]==base[k] for k in current)
                if branch!='full' or h!=22:assert current==base
    base=mapped[('harj','full',22)][1];cur=mapped[('lgbm_h22','full',22)][1]
    missing=sorted([k[0],str(k[1])] for k in base.keys()-cur.keys())
    j=json.loads((SRC/'join_metadata.json').read_text());assert missing==j['lgbm_h22_missing_origin_keys']
    assert not j['lgbm_h22_extra_origin_keys'] and len(missing)==4
    selection=json.loads((SRC/'xgb_selection_metadata.json').read_text())
    assert selection['columns_read']==['h','stupen','forma']
    source=REPO/selection['source']
    table=pc.read_csv(source,parse_options=pc.ParseOptions(delimiter=';'),convert_options=pc.ConvertOptions(include_columns=selection['columns_read']))
    assert table.to_pydict()==selection['metadata']
    paths=[SRC/n for n in ('PLAN.md','REPORT.md','metadata.py','metadata_v2.json','ADAPTER_CONTRACT.json','join_metadata.json','xgb_selection_metadata.json')]
    paths += [REPO/'models_v2/gl3v/gibrid'/n for n in ('puti.py','chtenie.py')]
    paths += [UP/'PhD_Vol_trading_gl3v_lgbm/models_v2/gl3v'/n for n in ('lgbm_nhry/build.py','lgbm_nhry/spec.py','lgbm_nh1/steps.py')]
    paths += [UP/'PhD_Vol_trading_gl3v_harj/models_v2/gl3v'/n for n in ('harj_centr/ct_spec.py','harj_centr/ct_dvizhok.py','harj_pod/pd_dvizhok.py')]
    paths += [UP/'PhD_Vol_trading_gl3v_xgb/models_v2/gl3v/xgbtik'/n for n in ('st38_ryad.py','windows.py','st29_group.py','st6_pick.py','st35_stages.py','st35_derive.py')]
    return dict(passed=True,scope='EXACT26_METADATA_CODE_ONLY',files=26,projections=26,aliases_bitwise=6,
        missing_LG_full_h22=missing,forecast_values_read=False,target_values_read=False,metrics_read=False,
        closed_refit=False,actual_final_admission=False,causal_admission='PENDING',
        source_sha256={str(p):sha(p) for p in paths})


if __name__=='__main__':
    got=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert got==json.loads(p.read_text())
    else:p.write_text(json.dumps(got,indent=2)+'\n')
    print('PASS: independent26 metadata projections; payload/refit/final admission false')
