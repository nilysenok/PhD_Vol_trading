# -*- coding: utf-8 -*-
"""Independent dev-only scoring/eligibility and source-boundary validation."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import gl3_r4_features as F


def main():
    tab=F.TABLES;out=F.OUT
    manifest=json.loads((tab/'manifest.json').read_text())
    candidates=pd.read_csv(tab/'candidates.csv');blocks=pd.read_csv(tab/'blocks.csv')
    backup=tab/'before_RVI_mask_fix';backup.mkdir(exist_ok=True)
    for name in ('candidates.csv','blocks.csv'):
        if not (backup/name).exists():shutil.copy2(tab/name,backup/name)
    a=F.read_dev(F.REG/'features_pit_v3.parquet',['date','ticker','close_RVI','rv'])
    assert a.groupby('date').close_RVI.nunique().max()<=1
    rvi=a.groupby('date').close_RVI.first().sort_index()
    ranks=rvi.rolling(253,min_periods=253).apply(lambda z:np.mean(z[:-1]<=z[-1]),raw=True)
    keys=['date','ticker','year'];checks=0;periods=[]
    for h in (1,5,22):
        d=F.read_dev(F.REG/f'gl3_r3/dev/predictions_h{h}.parquet',keys+['rv_actual','rv_pred','har_corr',f'tend{h}'])
        assert d[f'tend{h}'].max()<=F.LAST and d.ticker.nunique()==17
        def projection(path):
            p=F.read_dev(path,keys+['rv_pred'])
            p=d[keys].merge(p,on=keys,how='left',validate='1:1').rv_pred.values
            assert np.isfinite(p).all() and (p>0).all()
            return p
        def loss(p):
            r=d.rv_actual.values/p
            return r-np.log(r)-1
        def metrics(p):
            v=loss(p);result={str(y):float(np.mean(v[d.year==y])) for y in range(2017,2022)}
            result['mean_QLIKE']=float(np.mean(list(result.values())))
            sm=d.date.between('2020-03-01','2020-06-30')
            high=(d.date.map(ranks)>2/3)&d.year.between(2017,2021)
            result['stress_2020_MarJun']=float(v[sm].mean())
            result['stress_RVI_upper']=float(v[high].mean())
            return result
        final=metrics(d.rv_pred.values)
        b0=metrics(projection(out/'cache'/f'h{h}_direct_0.parquet'))
        nstress=int(((d.date.map(ranks)>2/3)&d.year.between(2017,2021)).sum())
        periods.append(dict(h=h,stress_RVI_rows=nstress,stress_2020_rows=int(d.date.between('2020-03-01','2020-06-30').sum())))
        for idx,row in candidates[candidates.h==h].iterrows():
            name=row.candidate
            if name=='FINAL':p=d.rv_pred.values
            elif name=='HAR_J_b':p=d.har_corr.values
            elif name=='MATCHED_B0':p=projection(out/'cache'/f'h{h}_direct_0.parquet')
            else:
                p=projection(out/'predictions'/f'{name}_h{h}.parquet')
                np.testing.assert_array_equal(p[d.year==2016],d.loc[d.year==2016,'rv_pred'].values)
            q=metrics(p)
            for key,value in q.items():
                if key!='stress_RVI_upper':assert abs(row[key]-value)<1e-12,(h,name,key)
                candidates.loc[idx,key]=value;checks+=1
            if name not in ('FINAL','HAR_J_b','MATCHED_B0'):
                wins=sum(q[str(y)]<final[str(y)] for y in range(2017,2022))
                stress=q['stress_2020_MarJun']<final['stress_2020_MarJun'] and q['stress_RVI_upper']<final['stress_RVI_upper']
                passed=wins>=3 and stress
                assert wins==row.years_better_final
                assert passed==(str(row.admitted).lower()=='true')
                candidates.loc[idx,'stress_pass']=stress
                candidates.loc[idx,'admitted']=passed
        for idx,row in blocks[blocks.h==h].iterrows():
            bits=1<<(int(row.block[1:])-1)
            p=projection(out/'cache'/f'h{h}_direct_{bits}.parquet')
            np.testing.assert_array_equal(p[d.year==2016],d.loc[d.year==2016,'rv_pred'].values)
            q=metrics(p)
            for key,value in q.items():
                if key!='stress_RVI_upper':assert abs(row[key]-value)<1e-12
                blocks.loc[idx,key]=value;checks+=1
            for key in ('mean_QLIKE','stress_2020_MarJun','stress_RVI_upper'):
                blocks.loc[idx,'delta_vs_final_'+key]=q[key]-final[key]
                blocks.loc[idx,'delta_vs_matched_'+key]=q[key]-b0[key]
        # K8 labels use daily RV only inside the same completed dev windows.
        aa=a.sort_values(['ticker','date'])
        yy=[]
        for j in range(1,h+1):
            z=aa[['date','ticker']].assign(y=aa.groupby('ticker').rv.shift(-j))
            yy.append(d[['date','ticker']].merge(z,on=['date','ticker'],how='left',validate='1:1').y.values)
        dailymean=np.column_stack(yy).mean(axis=1)
        np.testing.assert_allclose(dailymean,d.rv_actual.values,rtol=1e-9,atol=1e-12)
    training=pd.read_csv(tab/'training.csv')
    assert len(training)==manifest['trained_annual_models']
    for r in training.itertuples():
        assert pd.Timestamp(r.max_target_end)<pd.Timestamp(f'{r.year}-01-01')
    for r in manifest['reads']:
        assert 'test_locked' not in r['path']
        assert pd.Timestamp(r['last'])<pd.Timestamp('2022-01-01')
    greedy=json.loads((tab/'greedy.json').read_text())
    for r in greedy:
        assert len(r['selected_blocks'])<=3
        if r['context'].startswith('LOYO_'):assert int(r['context'][5:]) not in r['selection_years']
    mutations=pd.read_csv(tab/'feature_mutations.csv')
    assert mutations.future_mutation_invariant.all() and mutations.forward_day_shift_caught.all()
    assert manifest['control_read'] is False
    assert manifest['all_horizons_closed'] is True
    candidates.to_csv(tab/'candidates.csv',index=False);blocks.to_csv(tab/'blocks.csv',index=False)
    audit=dict(status='PASS',independent_metric_checks=checks,annual_model_boundaries_checked=len(training),
               mutations=len(mutations),score_years=[2017,2018,2019,2020,2021],stress_periods=periods,
               K8_daily_mean_matches_target=True,LOYO_choice_excludes_scored_year=True,control_read=False,
               stress_RVI_fix='Initialization2016 excluded; candidate2016 forecasts exactly equal incumbent; all eligibility outcomes unchanged.',
               code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (tab/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    (tab/'metric_fix.json').write_text(json.dumps(dict(issue='RVI stress aggregate initially included initialization2016; fixed to2017–2021.',new_fits=0,eligibility_unchanged=True,stress_periods=periods),ensure_ascii=False,indent=2))
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
