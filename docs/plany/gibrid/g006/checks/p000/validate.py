"""Полная проверка восстановленных профилей по опубликованной схеме."""
import json
from early import CARD,HERE,TICKERS,BOUNDS
from reconstruct import capture
from compare import match,digest
import pandas as pd
import numpy as np


def outputs(data):
    rv=data['VALUES_RV']
    for k in ('lag1','lag5','lag22','lag63'):
        rv[k+'_x']=rv.pop(k)
        rv[k+'_y']=rv.logrv
        q=pd.read_csv(CARD/'VALUES_RV.csv',usecols=['block','ticker','date',k+'_x',k+'_y','logrv'])
        assert q[k+'_y'].equals(q.logrv)
        q['date']=pd.to_datetime(q.date)
        joined=rv.merge(q,on=['block','ticker','date'],how='outer',validate='one_to_one',suffixes=['','_file'],indicator=True)
        assert joined._merge.eq('both').all()
        def pair(suffix):
            return joined[k+'_x'+suffix].notna() & joined[k+'_y'+suffix].notna()
        assert pair('').equals(pair('_file'))
        assert (~pair('')).sum()==68*int(k[3:])
    data['MARKET_VALUES'].rename(columns={'logrv':'market_y','market':'market_x'},inplace=True)
    b=data['VALUES_BARS']
    b.rename(columns={'usable':'valid24','open_complete':'open6','close_complete':'close6'},inplace=True)
    for f in ['valid24','open6','close6','turnover_valid','energy_valid']:
        b[f]=b[f].astype(int)
    c=data['COVERAGE']
    c.rename(columns=dict(n_axis='rv_rows',n_zero='rv_zero',n_nonfinite='rv_nonfinite',n_missing='missing_from_union',
              n_bar_dates='bar_dates',n_valid='valid24_days',n_open='open6_days',n_close='close6_days'),inplace=True)
    fields=['sector_exposure','fx_exposure','commodity_exposure','event_response','dividend_response','component_OOS_disagreement']
    rows=[]
    for block in BOUNDS:
        for ticker in TICKERS:
            for j,name in enumerate(fields):
                for h in ([0] if j<3 else [1,5,22]):
                    rows.append(dict(block=block,ticker=ticker,h=h,field=name,reason='source_not_admitted',
                                     reference=('DATA_MAP.csv; historical PIT group and factor passport required' if j<3 else 'KNOWN_BLOCKERS.md; exact early coverage and OOS provenance required')))
    data['UNAVAILABLE']=pd.DataFrame(rows)
    return data


def run(folder):
    schema=json.loads((CARD/'OUTPUT_SCHEMA.json').read_text())
    manifest=json.loads((CARD/'ADMISSION.json').read_text())
    for f in ['P000_PROFILE_CARD.md','OUTPUT_CONTRACT.md','OUTPUT_SCHEMA.json','FIELD_SPEC.csv']:
        assert digest(CARD/f)==manifest['sha256'][f]
    meta=json.loads((CARD/'RUN.json').read_text())
    assert meta['source_upper_bound']=='2018-12-31'
    assert (meta['seed'],meta['bootstrap'],meta['block_length'])==(600000,499,22)
    for k,v in meta['code_sha256'].items():
        assert manifest['sha256'][k]==v
    assert set(meta['outputs'])==set(schema)-{'INPUT_AUDIT'}
    meta['outputs']['INPUT_AUDIT']={'rows':136,'sha256':'06baa371d0cabfd241c83deb913852bfc3c28f41ce0efa9e00e42d2099d1a88a'}
    data=outputs(capture())
    assert set(data)==set(schema)
    records=[]
    keys=dict(PROFILE='block ticker h field',TASK_SUPPORT='block ticker h',COVERAGE='block ticker',
              INPUT_AUDIT='source_id block ticker',UNAVAILABLE='block ticker h field')
    for name in sorted(data):
        frame=data[name]
        assert set(frame.columns)==set(schema[name]),name
        numeric={s:1e-12 for s in frame.select_dtypes(include=['float64'])}
        path=folder/(name+'.csv')
        with path.open() as inp:
            assert inp.readline().strip().split(',')==schema[name]
        try:
            row=match(path,frame,keys.get(name,'block ticker date'),numeric)
        except AssertionError as issue:
            print(name,str(issue)[:1500],flush=True)
            continue
        assert row['sha256']==meta['outputs'][name]['sha256']
        assert row['rows']==meta['outputs'][name]['rows']
        print(row,flush=True)
        records.append(row)
    assert len(records)==len(data)
    pd.DataFrame(records).to_csv(HERE/'RESULT.csv',index=False)


if __name__=='__main__':
    run(CARD)
