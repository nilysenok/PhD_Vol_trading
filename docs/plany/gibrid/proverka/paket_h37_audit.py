"""Independent H37_G package reconstruction and tables."""
from pathlib import Path
import importlib.util
import math
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('prev',Path(__file__).with_name('krugi39_41.py'))
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
DOC=Path('docs/plany/gibrid/paket/H37_G');DATA=Path('data/regen/gl3v_gibrid/paket/H37_G')
KEY=['ticker','date','tp','rv']


def panel2026(h):
    p=pd.read_parquet(Path('data/regen/gl3v_gibrid/panel_r7')/f'PANEL_R7_Y2026_h{h}.parquet',columns=KEY+['f_xgb','v_m17'],filters=[('date','<=',pd.Timestamp('2026-02-03')),('tp','<=',pd.Timestamp('2026-02-03'))])
    return p.loc[p.v_m17,KEY+['f_xgb']].sort_values(['ticker','date']).reset_index(drop=True)


def frame(period,h):
    p=prev.source(period,h)
    if period=='extended':
        hj=pd.concat([prev.a.a.load('full',h),prev.ext.future(h)],ignore_index=True)
        p=p.merge(hj[['ticker','date','f']].rename(columns={'f':'K11'}),on=['ticker','date'],validate='one_to_one')
    else:p=p.assign(K11=p.f)
    k11=p.K11.to_numpy();k14=p.f_harj.to_numpy();lg=p.B.to_numpy();harj=(k11+k14)/2
    q=p[KEY].assign(H37_G=2*harj*lg/(harj+lg),HARJ_K11=k11,HARJ_K14=k14,LightGBM_component=lg)
    q['w_K11']=lg/(2*(harj+lg));q['w_K14']=q.w_K11;q['w_LGBM']=harj/(harj+lg)
    for component,weight in [('HARJ_K11','w_K11'),('HARJ_K14','w_K14'),('LightGBM_component','w_LGBM')]:q['contribution_'+component]=q[component]*q[weight]
    return q


def benchmarks(p,period,h):
    predictions={name:p[name].to_numpy() for name in ('H37_G','HARJ_K11','HARJ_K14','LightGBM_component')}
    losses={name:(p.rv/f-1-np.log(p.rv/f)).to_numpy() for name,f in predictions.items()}
    for component,label in [('lgbm','LightGBM_closed'),('xgb','XGBoost_shared')]:
        parts=['full','Y2026'] if period=='extended' else [period]
        rows=[];stored=[]
        for part in parts:
            if component=='xgb' and part=='Y2026':
                extra=panel2026(h).rename(columns={'f_xgb':'f'})
                rows.append(extra)
                stored.append(extra.assign(loss=extra.rv/extra.f-1-np.log(extra.rv/extra.f)))
                continue
            if component=='lgbm':
                root=prev.a.LG/'data/regen/gl3v_lgbm/nh/ryady';root=root/'ryady_2026' if part=='Y2026' else root
                tag=f'{part}_h{h}{"k1" if h==22 else ""}'
                path=root/f'LGBM_NH_{tag}.parquet';lp=root/f'LGBM_NH_POTERI_{tag}.parquet'
            else:
                root=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x026')
                path=root/f'XGB_X026_{"" if part=="full" else part+"_"}h{h}.parquet';lp=root/f'XGB_X026_POTERI_{part}_h{h}.parquet'
            rows.append(pd.read_parquet(path));stored.append(pd.read_parquet(lp))
        aligned=p[KEY].merge(pd.concat(rows)[['ticker','date','tp','rv','f']],on=['ticker','date'],suffixes=('','_r'),how='left',validate='one_to_one')
        assert aligned.f.notna().all();np.testing.assert_array_equal(aligned.tp,aligned.tp_r);np.testing.assert_array_equal(aligned.rv,aligned.rv_r)
        predictions[label]=aligned.f.to_numpy()
        loss=p[KEY].merge(pd.concat(stored)[['ticker','date','loss']],on=['ticker','date'],how='left',validate='one_to_one')
        assert loss.loss.notna().all();losses[label]=loss.loss.to_numpy()
        if component=='lgbm' and h==5:losses['LightGBM_component']=loss.loss.to_numpy()
    return predictions,losses


def metrics(p,f,loss):
    return [pd.Series(loss,index=p.index).groupby(p.ticker).mean().mean(),np.sqrt(np.mean((f-p.rv)**2))*1e4,np.mean(abs(f-p.rv))*1e4,len(p)]


def dm(p,difference,h):
    d=(difference/(17*p.groupby('ticker').ticker.transform('size'))).groupby(p.date).sum().to_numpy()
    c=d-d.mean();n=len(d);lag=max(h-1,int(4*(n/100)**(2/9)))
    variance=np.dot(c,c)+sum(2*(1-k/(lag+1))*np.dot(c[k:],c[:-k]) for k in range(1,lag+1))
    z=d.sum()/np.sqrt(variance)
    return d.sum(),z,math.erfc(abs(z)/np.sqrt(2))


def audit():
    summary=pd.read_csv(DOC/'SUMMARY.csv').set_index(['period','h','model'])
    annual=pd.read_csv(DOC/'PO_GODAM.csv').set_index(['period','h','model','year'])
    papers=pd.read_csv(DOC/'PO_BUMAGAM.csv').set_index(['period','h','model','ticker'])
    weights=pd.read_csv(DOC/'VESA_VO_VREMENI.csv',parse_dates=['date']).set_index(['period','h','date','component'])
    contributions=pd.read_csv(DOC/'VKLAD_KOMPONENT.csv',parse_dates=['date']).set_index(['period','h','date','component'])
    pair=pd.read_csv(DOC/'POPARNO.csv').set_index(['period','h','model']);pvalues={};checked=0
    cols=['QLIKE','RMSE x1e4','MAE x1e4','n']
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            p=frame(period,h);saved=pd.read_parquet(DATA/f'H37_G_{period}_h{h}.parquet')
            for col in p.columns:
                if pd.api.types.is_numeric_dtype(p[col]):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14);checked+=len(p)
                else:np.testing.assert_array_equal(p[col],saved[col])
            np.testing.assert_allclose(p[['w_K11','w_K14','w_LGBM']].sum(axis=1),1,atol=1e-15)
            np.testing.assert_allclose(p.filter(like='contribution_').sum(axis=1),p.H37_G,rtol=1e-13,atol=1e-15)
            predictions,losses=benchmarks(p,period,h)
            for name,f in predictions.items():
                np.testing.assert_allclose(metrics(p,f,losses[name]),summary.loc[(period,h,name),cols],rtol=1e-11,atol=1e-13)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(metrics(g,f[g.index],losses[name][g.index]),annual.loc[(period,h,name,year),cols],rtol=1e-11,atol=1e-13)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(metrics(g,f[g.index],losses[name][g.index]),papers.loc[(period,h,name,ticker),cols],rtol=1e-11,atol=1e-13)
                if name=='H37_G':continue
                for label,mask in [(period,np.ones(len(p),dtype=bool))]+([('full_bez2022',p.date.dt.year.ne(2022).to_numpy())] if period=='full' else []):
                    own=dm(p.loc[mask],pd.Series(losses[name]-losses['H37_G'],index=p.index).loc[mask],h)
                    key=(label,h,name);np.testing.assert_allclose(own,pair.loc[key,['delta_m17','dm','p2']],rtol=1e-10,atol=1e-13);pvalues[key]=own[-1]
            for col in ('w_K11','w_K14','w_LGBM'):
                grouped=p.groupby('date')[col].mean();target=weights.xs((period,h),level=('period','h')).xs(col,level='component').weight
                np.testing.assert_allclose(grouped.sort_index(),target.sort_index(),rtol=1e-12,atol=1e-14)
            for col in p.filter(like='contribution_'):
                grouped=p.groupby('date')[col].mean();target=contributions.xs((period,h),level=('period','h')).xs(col,level='component').mean_forecast_contribution
                np.testing.assert_allclose(grouped.sort_index(),target.sort_index(),rtol=1e-12,atol=1e-14)
    own=pd.DataFrame([dict(period=k[0],h=k[1],model=k[2],p2=v) for k,v in pvalues.items()])
    for _,g in own.groupby(['period','model']):np.testing.assert_allclose(prev.a.old.holm(g.p2.to_numpy()),[pair.loc[(r.period,r.h,r.model),'p2_holm3'] for r in g.itertuples()],rtol=1e-10,atol=1e-13)
    for period,g in own.loc[own.model.isin(['HARJ_K14','LightGBM_closed','XGBoost_shared'])].groupby('period'):
        np.testing.assert_allclose(prev.a.old.holm(g.p2.to_numpy()),[pair.loc[(r.period,r.h,r.model),'p2_holm_closed_family'] for r in g.itertuples()],rtol=1e-10,atol=1e-13)
        assert len(g)==9
    for filename,periods in [('TABL_3_5.csv',['T2019']),('TABL_3_6.csv',['full','extended'])]:
        table=pd.read_csv(DOC/filename)
        assert len(table)==sum(summary.index.get_level_values('period').isin(periods))/3
        for row in table.to_dict('records'):
            for h in (1,5,22):
                for metric in cols:
                    np.testing.assert_allclose(row[f'{metric} h={h}'],summary.loc[(row['period'],h,row['model']),metric],rtol=1e-12,atol=1e-13)
    pd.testing.assert_frame_equal(pd.read_csv(DOC/'TABL_3_7.csv'),pair.reset_index())
    table=pd.read_csv(DOC/'TABL_3_8.csv')
    assert len(table)==len(summary)
    for row in table.to_dict('records'):
        metric=next(m for m in cols[:3] if row['row'].startswith(m+' '))
        model=row['row'][len(metric)+1:]
        for h in (1,5,22):np.testing.assert_allclose(row[str(h)],summary.loc[(row['period'],h,model),metric],rtol=1e-12,atol=1e-13)
    for record in pd.read_csv(DOC/'SOURCE_MANIFEST.csv').itertuples():
        if '#' in record.path:
            raw=record.path.split('#')[0];h=int(Path(raw).stem.split('_h')[-1])
            value=hashlib.sha256(panel2026(h).to_csv(index=False).encode()).hexdigest()
        else:value=hashlib.sha256(Path(record.path).read_bytes()).hexdigest()
        assert value==record.sha256
    for line in (DATA/'SHA256SUMS.txt').read_text().splitlines():
        digest,filename=line.split()
        assert hashlib.sha256((DATA/filename).read_bytes()).hexdigest()==digest
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            source=pd.read_parquet(DATA/f'H37_G_{period}_h{h}.parquet')
            sigma=pd.read_parquet(DATA/f'SIGMA_H37_G_{period}_h{h}.parquet')
            pd.testing.assert_frame_equal(source[KEY[:3]],sigma[KEY[:3]])
            np.testing.assert_array_equal(source.H37_G,sigma.f)
            np.testing.assert_allclose(sigma.sigma**2,sigma.f,rtol=1e-14,atol=1e-16)
        sigma=pd.read_parquet(DATA/f'SIGMA_H37_G_h{h}.parquet')
        extended=pd.read_parquet(DATA/f'SIGMA_H37_G_extended_h{h}.parquet')
        pd.testing.assert_frame_equal(sigma,extended)
        urez=pd.read_parquet(DATA/f'UREZ_H37_G_h{h}.parquet')
        source=pd.read_parquet(DATA/f'H37_G_extended_h{h}.parquet').loc[lambda p:p.date.dt.year.le(2025)].reset_index(drop=True)
        pd.testing.assert_frame_equal(source[KEY],urez[KEY])
        np.testing.assert_array_equal(source.H37_G,urez.f)
        np.testing.assert_allclose(urez.rv/urez.f-1-np.log(urez.rv/urez.f),urez.loss,atol=1e-14,rtol=1e-12)
    print('H37_G package:',checked,'row comparisons, metrics/attribution/weights/pairwise/Holm PASS')


if __name__=='__main__':audit()
