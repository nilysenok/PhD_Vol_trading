"""Focused metadata audit; no model imports, forecast values, or target values."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
DEV=Path('/Users/nilysenok/Developer')
LG=DEV/'PhD_Vol_trading_gl3v_lgbm'
XG=DEV/'PhD_Vol_trading_gl3v_xgb'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    result={'forecast_values_read':False,'target_values_read':False,'fit_executed':False,
            'numerical_source_admitted':False,'lg_candidates':[],'xgb_candidates':[],
            'producer_code':[]}
    for rel,cols in [('nh/h1/N.dev.parquet',['date','ticker','part','seed','step']),
                     ('nh/t19e/VAL18_CHLENY.parquet',['date','ticker','view','seed'])]:
        p=LG/'data/regen/gl3v_lgbm'/rel
        pf=pq.ParquetFile(p)
        df=pq.read_table(p,columns=cols,filters=[('date','<',datetime(2019,1,1))]).to_pandas()
        groups=['part','seed','step'] if 'part' in cols else ['view','seed']
        summaries=[]
        for key,d in df.groupby(groups,dropna=False):
            summaries.append(dict(group=str(key),rows=len(d),date_min=str(d.date.min()),date_max=str(d.date.max()),tickers=d.ticker.nunique()))
        result['lg_candidates'].append(dict(path=str(p),sha256=sha(p),schema=pf.schema_arrow.names,
            total_metadata_rows=pf.metadata.num_rows,read_columns=cols,groups=summaries))
    for region in ('ostatki','period2/ostatki'):
        for anchor in (2017,2019):
            for h,stage in [(1,'T28lxc62gv100'),(5,'T28lxc62gv25'),(22,'T28lxc62gv25')]:
                paths=sorted((XG/'data/regen/gl3v/XGBTIK'/region/stage).glob(f'*_h{h}_{anchor}.parquet'))
                rec=dict(region=region,stage=stage,h=h,anchor=anchor,files=[],rows=0)
                for p in paths:
                    pf=pq.ParquetFile(p)
                    assert set(['ticker','date','rv','y','yhat'])<=set(pf.schema_arrow.names)
                    d=pq.read_table(p,columns=['date','ticker'],filters=[('date','<',datetime(2019,1,1))]).to_pandas()
                    assert not d.duplicated(['date','ticker']).any()
                    assert d.date.dt.year.eq(anchor-1).all()
                    rec['rows']+=len(d)
                    rec['files'].append(dict(path=str(p),sha256=sha(p),rows=len(d),
                        schema=pf.schema_arrow.names,date_min=str(d.date.min()),date_max=str(d.date.max())))
                result['xgb_candidates'].append(rec)
    j=json.loads((LG/'data/regen/gl3v_lgbm/nh/h1/N.dev.json').read_text())
    result['lg_step_fitcuts']=[dict(seed=seed,group=group,**{k:r[k] for k in
        ('year','n_fit','n_es','n_test','max_tp_fit','max_tp_ref') if k in r})
        for seed,groups in j['steps'].items() for group,records in groups.items()
        for r in records if r['year'] in (2017,2019)]
    code=[LG/'models_v2/gl3v/lgbm_nh1/steps.py',LG/'models_v2/gl3v/lgbm_nh1/dev.py',
          LG/'models_v2/gl3v/lgbm_h1f/devcmp.py',LG/'models_v2/gl3v/t3/eng.py',
          LG/'models_v2/gl3v/t3c10/fit.py',LG/'models_v2/gl3v/lgbm_nht5/members.py',
          LG/'models_v2/gl3v/lgbm_nht5/val18.py',LG/'models_v2/gl3v/lgbm_nhv/h5v.py',
          LG/'models_v2/gl3v/lgbm_nh5/fit.py',LG/'models_v2/gl3v/lgbm_nh5/spec.py',
          LG/'models_v2/gl3v/lgbm_nht5/spec.py',LG/'models_v2/gl3v/lgbm_nht/chain.py',
          LG/'models_v2/gl3v/lgbm_t19/h5.py',LG/'models_v2/gl3v/t3s2/spec.py',
          LG/'models_v2/gl3v/us/lgbc.py',LG/'models_v2/gl3v/t3c5/fit.py',
          XG/'models_v2/gl3v/xgbtik/windows.py',XG/'models_v2/gl3v/xgbtik/st29_group.py',
          XG/'models_v2/gl3v/xgbtik/st35_derive.py',XG/'models_v2/gl3v/xgbtik/consts.py',
          XG/'models_v2/gl3v/xgbtik/st29_cell.py']
    result['lg_focused_extra_paths']=[str(p) for p in (LG/'data/regen/gl3v_lgbm').rglob('*')
        if p.is_file() and any(x in p.name.lower() for x in ('oof','calibr','.zip'))]
    result['producer_code']=[dict(path=str(p),sha256=sha(p)) for p in code]
    (HERE/'metadata.json').write_text(json.dumps(result,ensure_ascii=False,default=str)+'\n')
    print('PASS: focused LG/XGB metadata only; numerical source admission remains false')
    for x in result['xgb_candidates']:
        print(x['region'],x['h'],x['anchor'],len(x['files']),x['rows'])

if __name__=='__main__':
    main()
