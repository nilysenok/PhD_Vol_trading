"""Точные веса и бенчмарки уже опубликованного H37_G."""
import numpy as np
import pandas as pd
from . import chtenie,metr,puti,znach
from .krug37 import inputs
from .krug36_38_extended import source

DOC=puti.REPO/'docs/plany/gibrid/paket/H37_G'
DATA=puti.REPO/'data/regen/gl3v_gibrid/paket/H37_G'
KEY=['ticker','date','tp','rv']
PERIODS=('full','T2019','extended')


def frame(period,h):
    p=source(37,h) if period=='extended' else inputs(period,h)
    p=p.reset_index(drop=True)
    f11=p.f.to_numpy();f14=p.f_harj.to_numpy();lg=p.B.to_numpy()
    a=(f11+f14)/2
    wa=lg/(a+lg);wb=a/(a+lg)
    p=p[KEY].assign(H37_G=2/(1/a+1/lg),HARJ_K11=f11,HARJ_K14=f14,
                    LightGBM_component=lg,w_K11=wa/2,w_K14=wa/2,w_LGBM=wb)
    for component,weight in [('HARJ_K11','w_K11'),('HARJ_K14','w_K14'),('LightGBM_component','w_LGBM')]:
        p[f'contribution_{component}']=p[component]*p[weight]
    np.testing.assert_allclose(p.H37_G,p.filter(like='contribution_').sum(axis=1),rtol=2e-15,atol=1e-18)
    np.testing.assert_allclose(p[['w_K11','w_K14','w_LGBM']].sum(axis=1),1,rtol=0,atol=3e-16)
    old=pd.read_parquet(puti.REPO/f'data/regen/gl3v_gibrid/krug_37/H37_G_{period}_h{h}.parquet')
    pd.testing.assert_frame_equal(p[KEY],old[KEY],check_dtype=False)
    np.testing.assert_array_equal(p.H37_G,old.H37_G)
    return p


def benchmarks(p,period,h):
    predictions={name:p[name].to_numpy() for name in ('H37_G','HARJ_K11','HARJ_K14','LightGBM_component')}
    losses={name:metr.qlike(f,p.rv) for name,f in predictions.items()}
    if h==5:
        _,stored=chtenie.zagruzit('lgbm','full' if period=='extended' else period,h,bez_signala=True)
        if period=='extended':
            _,extra=chtenie.zagruzit('lgbm','Y2026',h,bez_signala=True)
            stored=pd.concat([stored,extra],ignore_index=True)
        aligned=p[KEY].merge(stored[['ticker','date','loss']],on=['ticker','date'],how='left',validate='one_to_one')
        if aligned.loss.isna().any():raise ValueError('Нет потерь трёх зёрен')
        losses['LightGBM_component']=aligned.loss.to_numpy()
    for comp,label in [('lgbm','LightGBM_closed'),('xgb','XGBoost_shared')]:
        
        base,stored=chtenie.zagruzit(comp,'full' if period=='extended' else period,h)
        if period=='extended':
            if comp=='xgb':
                from . import paket_dannye as provider
                panel=provider.zagruzit(h,'Y2026',None,'H37_G',puti.REPO/'data/regen/gl3v_gibrid/panel_r7')
                extra=panel[KEY].assign(f=panel.f_xgb)
                if extra.f.isna().any():raise ValueError('Нет XGB2026')
                exloss=extra.assign(loss=metr.qlike(extra.f,extra.rv))
            else:
                extra,exloss=chtenie.zagruzit(comp,'Y2026',h)
            base=pd.concat([base,extra],ignore_index=True)
            stored=pd.concat([stored,exloss],ignore_index=True)
        m=p[KEY].merge(base[['ticker','date','tp','rv','f']],on=['ticker','date'],how='left',suffixes=('','_b'),validate='one_to_one')
        if m.f.isna().any():raise ValueError('Не совпали ключи бенчмарка')
        pd.testing.assert_series_equal(m.tp,m.tp_b,check_names=False)
        pd.testing.assert_series_equal(m.rv,m.rv_b,check_names=False)
        predictions[label]=m.f.to_numpy()
        loss=p[KEY].merge(stored[['ticker','date','loss']],on=['ticker','date'],how='left',validate='one_to_one')
        if loss.loss.isna().any():raise ValueError('Нет потерь бенчмарка')
        losses[label]=loss.loss.to_numpy()
    return predictions,losses


def metrics(p,f,loss):
    mean_loss=pd.Series(loss,index=p.index).groupby(p.ticker).mean().mean()
    return {'QLIKE':float(mean_loss),'RMSE x1e4':float(np.sqrt(np.mean((f-p.rv)**2))*1e4),
            'MAE x1e4':float(np.mean(abs(f-p.rv))*1e4),'n':len(p)}


def pairwise(p,losses,period,h):
    n=p.groupby('ticker').date.transform('size')
    rows=[]
    for name,loss in losses.items():
        if name=='H37_G':continue
        differences=(loss-losses['H37_G'])/(17*n)
        d=differences.groupby(p.date).sum().sort_index()
        rows.append(dict(period=period,h=h,model=name,delta_m17=float(d.sum()),**znach.dm(d.to_numpy(),h)))
    return rows
