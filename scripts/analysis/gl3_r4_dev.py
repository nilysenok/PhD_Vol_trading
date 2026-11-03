# -*- coding: utf-8 -*-
"""Closed round4 dev experiment. No control reader; one fixed learner.

python3 -u scripts/analysis/gl3_r4_dev.py
"""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_k]='2'

import gzip
import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize, minimize_scalar

import gl3_r4_features as F
from ftp_stats import qloss

ROOT=F.ROOT;REG=F.REG;OUT=F.OUT;TABLES=F.TABLES
YEARS=(2017,2018,2019,2020,2021)
PARAMS=dict(learning_rate=.03,num_leaves=15,min_data_in_leaf=100,lambda_l2=10.,max_delta_step=1.,
            feature_fraction=1.,bagging_fraction=1.,bagging_freq=0,seed=42,num_threads=2,
            verbosity=-1,deterministic=True,force_col_wise=True,metric='None')
COUNTS=[];WEIGHTS=[];GREEDY=[];BLOCK_ROWS=[];ROWS=[];IMPORTANCE=[]


def log(msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),msg,flush=True)


def status(msg):
    log(msg)
    (TABLES/'STATUS.json').write_text(json.dumps(dict(status=msg,trained=len(COUNTS),weight_fits=len(WEIGHTS),time_utc=pd.Timestamp.now(tz='UTC').isoformat()),ensure_ascii=False,indent=2))


def objective(pred,ds):
    u=ds.get_label()*np.exp(-pred)
    w=ds.get_weight()
    if w is None:w=1.
    return w*(1-u),w*u


def score(d,p):
    losses=qloss(d.rv_actual.values,np.asarray(p))
    q={str(y):float(losses[d.year.values==y].mean()) for y in YEARS}
    q['mean_QLIKE']=float(np.mean(list(q.values())))
    masks={'stress_2020_MarJun':d.date.between('2020-03-01','2020-06-30').values,
           'stress_RVI_upper':d.stress_RVI.values.astype(bool)&d.year.isin(YEARS).values}
    for name,m in masks.items():q[name]=float(losses[m].mean())
    return q


def block_names(mask):
    return [f'B{k+1}' for k in range(6) if mask&(1<<k)]


def optimal_weight(y,f,b):
    if not len(y):return .5
    fun=lambda u:float(qloss(y,b+u*(f-b)).mean())
    res=minimize_scalar(fun,bounds=(0.,1.),method='bounded',options={'xatol':1e-8})
    assert res.success
    # Exact endpoints are valid solutions, not near-endpoint pseudo-changes.
    return min((1.,0.,float(res.x)),key=lambda w:fun(w))


def load_booster(path):
    path=Path(path)
    if path.exists():return lgb.Booster(model_file=str(path))
    with gzip.open(str(path)+'.gz','rt',encoding='utf-8') as file:
        return lgb.Booster(model_str=file.read())


class Experiment:
    def __init__(self,h,a,basecols,events):
        self.h=h;self.a=a;self.cache={}
        cols=['date','ticker','year','step','rv_actual','rv_pred','har_raw','har_corr',f'tend{h}']
        d=F.read_dev(REG/f'gl3_r3/dev/predictions_h{h}.parquet',cols)
        x,self.blocks=F.build(a,events,h)
        d=d.merge(x,on=['date','ticker'],how='left',validate='1:1')
        self.basecols=list(basecols)
        if h==22:
            self.basecols=[c for c in basecols if c in ('rv','rv_d','rv_w','rv_m','jump','jump_lag1','jump_lag5','jump_lag22','bv','rsv_neg','rsv_pos')]
        d=d.merge(a[['date','ticker']+self.basecols],on=['date','ticker'],how='left',validate='1:1')
        if h==1:
            p=REG/'features_pit_v3_rrv.parquet'
            rr=[c for c in pq.read_schema(p).names if c.startswith('rrv_') and 'target' not in c]
            d=d.merge(F.read_dev(p,['date','ticker']+rr),on=['date','ticker'],how='left',validate='1:1')
            self.basecols+=rr
            hp=F.read_dev(REG/'D22/HXP_lnall.parquet',['date','ticker']+[f'hxp_1_{k}' for k in range(1,7)])
            d=d.merge(hp,on=['date','ticker'],how='left',validate='1:1')
            d['hxp_current']=np.nan
            for year in range(2016,2022):
                m=d.year==year;d.loc[m,'hxp_current']=d.loc[m,f'hxp_1_{year-2015}']
            self.basecols+=['hxp_current']
            # Existing D22 log-gap feature; B1 adds standardized/share information.
            d['r2_on']=np.log(d.b1_gap.pow(2)+1e-6);self.basecols+=['r2_on']
            self.blocks['B1']=[c for c in self.blocks['B1'] if c!='b1_gap']
        if h==5:
            p=REG/'features_pit_v3_d7_h5.parquet'
            dc=[c for c in pq.read_schema(p).names if c.startswith('d7_') and not c.startswith('d7_cal_')]
            d=d.merge(F.read_dev(p,['date','ticker']+dc),on=['date','ticker'],how='left',validate='1:1')
            self.basecols+=dc
        d['ln_incumbent']=np.log(d.rv_pred);d['ln_har']=np.log(d.har_raw)
        self.basecols+=['ln_incumbent','ln_har']+[c for c in d if c.startswith('window_')]
        self.basecols=list(dict.fromkeys(self.basecols))
        self.d=d.sort_values(['date','ticker']).reset_index(drop=True)
        assert self.d[f'tend{h}'].max()<=F.LAST and self.d.date.max()<=F.LAST
        assert self.d.ticker.nunique()==17
        self.baseline=score(self.d,self.d.rv_pred.values)
        # Future daily RV labels are prepared from dev rows only, for K8 training.
        self.daily=[]
        for j in range(1,h+1):
            z=a[['date','ticker']].assign(y=a.groupby('ticker').rv.shift(-j))
            self.daily.append(self.d[['date','ticker']].merge(z,on=['date','ticker'],how='left',validate='1:1').y.values)

    def columns(self,mask):
        return self.basecols+sum([self.blocks[b] for b in block_names(mask)],[])

    def fit(self,mask,kind='direct'):
        key=(mask,kind)
        if key in self.cache:return self.cache[key]
        assert bin(mask).count('1')<=3
        cols=self.columns(mask);d=self.d;h=self.h
        prefix=f'h{h}_{kind}_{mask}'
        path=OUT/'cache'/f'{prefix}.parquet'
        x=d[cols].replace([np.inf,-np.inf],np.nan).to_numpy(dtype=np.float32)
        pred=d.rv_pred.values.copy()
        models={}
        if path.exists():
            saved=pd.read_parquet(path)
            pd.testing.assert_frame_equal(saved[['date','ticker','year']],d[['date','ticker','year']])
            for year in YEARS:
                modelpath=OUT/'models'/f'{prefix}_{year}.txt'
                model=load_booster(modelpath);va=d.year==year
                if kind=='daily':
                    total=np.zeros(int(va.sum()))
                    for j in range(1,h+1):total+=np.exp(model.predict(np.column_stack([x[va],np.full(int(va.sum()),j,np.float32)])))
                    pred[va]=d.loc[va,'rv_pred'].values*total/h
                else:pred[va]=d.loc[va,'rv_pred'].values*np.exp(model.predict(x[va]))
                models[year]=modelpath
            np.testing.assert_allclose(saved.rv_pred.values,pred,rtol=1e-12,atol=0)
            result=dict(pred=pred,score=score(d,pred),models=models,columns=cols)
            self.cache[key]=result
            return result
        for year in YEARS:
            modelpath=OUT/'models'/f'{prefix}_{year}.txt'
            tr=(d.year<year)&(d[f'tend{h}']<pd.Timestamp(f'{year}-01-01'))
            va=d.year==year
            xt=x[tr];y=d.loc[tr,'rv_actual'].values/d.loc[tr,'rv_pred'].values
            weights=np.where(d.loc[tr,'stress_RV'].values,2.,1.) if kind=='weighted' else np.ones(int(tr.sum()))
            if kind=='daily':
                xt=np.repeat(xt,h,axis=0)
                xt=np.column_stack([xt,np.tile(np.arange(1,h+1),int(tr.sum())).astype(np.float32)])
                yy=np.column_stack(self.daily)[tr.values]
                y=(yy/d.loc[tr,'rv_pred'].values[:,None]).ravel()
                weights=np.ones(len(y))/h
                valid=np.isfinite(y)&(y>1e-12)
                xt=xt[valid];y=y[valid];weights=weights[valid]
            before=time.time()
            model=lgb.train({**PARAMS,'objective':objective},lgb.Dataset(xt,label=y,weight=weights,free_raw_data=True),num_boost_round=200)
            model.save_model(str(modelpath))
            if kind=='daily':
                total=np.zeros(int(va.sum()))
                for j in range(1,h+1):total+=np.exp(model.predict(np.column_stack([x[va],np.full(int(va.sum()),j,np.float32)])))
                pred[va]=d.loc[va,'rv_pred'].values*total/h
            else:pred[va]=d.loc[va,'rv_pred'].values*np.exp(model.predict(x[va]))
            assert np.isfinite(pred[va]).all() and (pred[va]>0).all()
            row=dict(h=h,kind=kind,mask=mask,feature_revision=('B3_rate_fix' if h==22 and mask&4 else 'original'),blocks=block_names(mask),year=year,n=len(y),trees=model.current_iteration(),seconds=time.time()-before,max_target_end=str(d.loc[tr,f'tend{h}'].max()))
            COUNTS.append(row)
            with (TABLES/'training.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            models[year]=modelpath
        result=dict(pred=pred,score=score(d,pred),models=models,columns=cols)
        d[['date','ticker','year']].assign(rv_pred=pred).to_parquet(path,index=False)
        self.cache[key]=result
        status(f'h={h} {kind} {block_names(mask)} Q={result["score"]["mean_QLIKE"]:.6f}; fits={len(COUNTS)}')
        return result

    def choose_pack(self,years,context):
        def criterion(mask):
            q=self.fit(mask)['score'];return np.mean([q[str(y)] for y in years])
        remaining=list(range(6))
        mask=0;previous=np.inf
        for stage in range(1,4):
            alternatives=[mask|(1<<b) for b in remaining]
            picked=min(alternatives,key=lambda m:(criterion(m),m))
            value=criterion(picked)
            GREEDY.append(dict(h=self.h,context=context,stage=stage,selected_mask=picked,selected_blocks=block_names(picked),selection_years=years,QLIKE=float(value)))
            if value>=previous:break
            mask=picked;previous=value
            remaining=[b for b in remaining if not mask&(1<<b)]
        return mask

    def mix(self,basepred,mode,label,years=YEARS,source_mask=0):
        d=self.d;pred=d.rv_pred.values.copy();b=d.har_corr.values;f=np.asarray(basepred)
        for year in years:
            va=d.year==year
            eligible=(d.year<year)&(d[f'tend{self.h}']<pd.Timestamp(f'{year}-01-01'))
            dates=sorted(d.loc[eligible,'date'].unique())[-252:]
            tr=eligible&d.date.isin(dates)
            yy=d.loc[tr,'rv_actual'].values;ff=f[tr];bb=b[tr]
            if np.array_equal(ff,bb):
                pred[va]=bb[0]*0+b[va]
                params={'identical':True}
            elif mode=='two':
                w=[]
                for state in (0,1):
                    m=d.loc[tr,'rvi_high'].values==state
                    w.append(optimal_weight(yy[m],ff[m],bb[m]))
                ww=np.where(d.loc[va,'rvi_high'].values>0,w[1],w[0])
                pred[va]=b[va]+ww*(f[va]-b[va]);params={'w_low':w[0],'w_high':w[1]}
            else:
                r=np.log(d.loc[tr,'rvi_level'].values);center=float(np.mean(r));sd=max(float(np.std(r)),1e-6)
                z=(r-center)/sd
                def fun(theta):
                    eta=np.clip(theta[0]+theta[1]*z,-30,30);w=1/(1+np.exp(-eta));p=bb+w*(ff-bb)
                    loss=float(qloss(yy,p).mean());g=(p-yy)/(p*p)*(ff-bb)*w*(1-w)
                    return loss,np.array([g.mean(),(g*z).mean()])
                res=minimize(fun,[0.,0.],jac=True,bounds=[(-8,8),(-8,8)],method='L-BFGS-B',options={'maxiter':300})
                assert res.success or np.linalg.norm(res.jac)<1e-5,res.message
                zv=(np.log(d.loc[va,'rvi_level'].values)-center)/sd
                w=1/(1+np.exp(-np.clip(res.x[0]+res.x[1]*zv,-30,30)))
                pred[va]=b[va]+w*(f[va]-b[va]);params={'a':float(res.x[0]),'b':float(res.x[1]),'center':center,'sd':sd}
            WEIGHTS.append(dict(h=self.h,candidate=label,source_mask=source_mask,feature_revision=('B3_rate_fix' if self.h==22 and source_mask&4 else 'original'),year=year,n=int(tr.sum()),params=params,max_target_end=str(d.loc[tr,f'tend{self.h}'].max())))
            with (TABLES/'weight_fits.jsonl').open('a') as file:file.write(json.dumps(WEIGHTS[-1],ensure_ascii=False)+'\n')
        return pred

    def importance(self,mask,kind,context):
        fit=self.fit(mask,kind);d=self.d;x=d[fit['columns']].to_numpy(dtype=np.float32)
        for year in YEARS:
            model=load_booster(fit['models'][year])
            gain=model.feature_importance(importance_type='gain')
            for col,v in zip(fit['columns'],gain):IMPORTANCE.append(dict(h=self.h,context=context,year=year,feature=col,metric='gain',value=float(v)))
            for stress,m in [('stress_2020_MarJun',(d.year==2020)&d.date.between('2020-03-01','2020-06-30')),
                             ('stress_RVI_upper',(d.year==year)&d.stress_RVI.astype(bool))]:
                m=m&(d.year==year)
                if not m.any():continue
                shap=np.abs(model.predict(x[m],pred_contrib=True)[:,:-1]).mean(axis=0)
                for col,v in zip(fit['columns'],shap):IMPORTANCE.append(dict(h=self.h,context=context,year=year,feature=col,metric=stress+'_mean_abs_SHAP',value=float(v)))


def main():
    TABLES.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    for p in ['cache','models','predictions']:(OUT/p).mkdir(exist_ok=True)
    if (TABLES/'manifest.json').exists():raise SystemExit('Completed dev already exists; no automatic rerun.')
    if (TABLES/'training.jsonl').exists():
        COUNTS.extend(json.loads(line) for line in (TABLES/'training.jsonl').read_text().splitlines())
    if (TABLES/'weight_fits.jsonl').exists():
        WEIGHTS.extend(json.loads(line) for line in (TABLES/'weight_fits.jsonl').read_text().splitlines())
    a,basecols,events=F.inputs()
    F.mutation_checks(a,events).to_csv(TABLES/'feature_mutations.csv',index=False)
    status('All new-feature mutation checks passed; model dev starts')
    winners={};predpaths={}
    for h in (1,5,22):
        ex=Experiment(h,a,basecols,events);d=ex.d
        matched=ex.fit(0)
        for i in range(6):
            fit=ex.fit(1<<i)
            row=dict(h=h,block=f'B{i+1}',**fit['score'])
            for name in ['mean_QLIKE','stress_2020_MarJun','stress_RVI_upper']:
                row['delta_vs_final_'+name]=fit['score'][name]-ex.baseline[name]
                row['delta_vs_matched_'+name]=fit['score'][name]-matched['score'][name]
            BLOCK_ROWS.append(row)
        packs={y:ex.choose_pack([v for v in YEARS if v!=y],f'LOYO_{y}') for y in YEARS}
        full=ex.choose_pack(list(YEARS),'full_dev')
        p5=d.rv_pred.values.copy();p6=p5.copy();p8=p5.copy()
        p7two=p5.copy();p7log=p5.copy()
        for year,mask in packs.items():
            m=d.year==year
            direct=ex.fit(mask);p5[m]=direct['pred'][m]
            weighted=ex.fit(mask,'weighted');p6[m]=weighted['pred'][m]
            # Each fold uses its fixed selected pack for the historical OOS leg
            # of regime fitting, never the current evaluation-year losses.
            tw=ex.mix(direct['pred'],'two',f'K7_two_LOYO{year}',years=(year,),source_mask=mask)
            lg=ex.mix(direct['pred'],'logistic',f'K7_logistic_LOYO{year}',years=(year,),source_mask=mask)
            p7two[m]=tw[m];p7log[m]=lg[m]
            if h>1:p8[m]=ex.fit(mask,'daily')['pred'][m]
        candidates={'K4_two':ex.mix(d.rv_pred.values,'two','K4_two'),
                    'K4_logistic':ex.mix(d.rv_pred.values,'logistic','K4_logistic'),
                    'K5':p5,'K6':p6,'K7_two':p7two,'K7_logistic':p7log}
        if h>1:candidates.update(K8_direct=p5,K8_daily=p8)
        admissible=[]
        for name,p in candidates.items():
            q=score(d,p);wins=sum(q[str(y)]<ex.baseline[str(y)] for y in YEARS)
            stress=(q['stress_2020_MarJun']<ex.baseline['stress_2020_MarJun'] and q['stress_RVI_upper']<ex.baseline['stress_RVI_upper'])
            passed=wins>=3 and stress
            ROWS.append(dict(h=h,candidate=name,**q,years_better_final=wins,stress_pass=stress,admitted=passed))
            if passed:admissible.append(name)
            path=OUT/'predictions'/f'{name}_h{h}.parquet'
            d[['date','ticker','year']].assign(rv_pred=p).to_parquet(path,index=False)
        for ref,col in [('FINAL','rv_pred'),('HAR_J_b','har_corr'),('MATCHED_B0',None)]:
            q=score(d,d[col].values if col else matched['pred'])
            ROWS.append(dict(h=h,candidate=ref,**q))
        winner=min(admissible,key=lambda name:(score(d,candidates[name])['mean_QLIKE'],list(candidates).index(name))) if admissible else None
        winners[h]=dict(winner=winner,full_dev_blocks=block_names(full),LOYO_blocks={str(y):block_names(m) for y,m in packs.items()},
                        status='awaiting_owner_approval' if winner else 'closed_no_admissible_candidate')
        # Attribution of selected K5 packs even if the winner is a pure regime.
        for mask in sorted(set(packs.values())|{full}):ex.importance(mask,'direct','K5_selected_pack_'+str(mask))
        pd.DataFrame(BLOCK_ROWS).to_csv(TABLES/'blocks.csv',index=False)
        pd.DataFrame(ROWS).to_csv(TABLES/'candidates.csv',index=False)
        pd.DataFrame(GREEDY).to_json(TABLES/'greedy.json',orient='records',force_ascii=False,indent=2)
        status(f'h={h} completed: {winners[h]["status"]}, winner={winner}, full_blocks={block_names(full)}')
    pd.DataFrame(COUNTS).to_csv(TABLES/'training.csv',index=False)
    pd.DataFrame(WEIGHTS).to_json(TABLES/'regime_weights.json',orient='records',force_ascii=False,indent=2)
    pd.DataFrame(IMPORTANCE).to_csv(TABLES/'importance.csv',index=False)
    inputs=dict(machine=platform.platform(),lightgbm=lgb.__version__,winners=winners,parameters=PARAMS,trees=200,
                trained_annual_models=len(COUNTS),unique_trained_designs=len({(r['h'],r['kind'],r['mask'],r.get('feature_revision','original')) for r in COUNTS}),
                regime_fit_evaluations=len(WEIGHTS),logical_candidate_rows=sum(6 if h==1 else 8 for h in (1,5,22)),
                control_read=False,reads=F.READS,official_journal_edited=False,
                all_horizons_closed=all(v['winner'] is None for v in winners.values()))
    (TABLES/'manifest.json').write_text(json.dumps(inputs,ensure_ascii=False,indent=2))
    status('Round4 dev complete; control remains unread')


if __name__=='__main__':main()
