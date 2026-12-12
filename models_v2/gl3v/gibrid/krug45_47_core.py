"""К48–50: сырые прогнозы без фильтра будущих целей."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import chtenie
from .krug39_41_core import EVENT,PRICE,prices,prepare as original_prepare
from .krug42_44_core import events,forecast as status_forecast,prove_future as status_prove

RULES={45:('T22','T63','T252'),46:('EXP','INV','SQUARED'),47:('C05','C10','C20')}


@lru_cache(None)
def raw(period,h,only_harj=False):
    periods=('full','Y2026') if period=='extended' else (period,)
    frames=[]
    for tag in periods:
        harj,_=chtenie.zagruzit('harj',tag,h)
        if tag=='T2019':harj=harj.loc[harj.date.dt.year.eq(2019)]
        p=harj[['ticker','date','f']].rename(columns={'f':'harj'})
        if not only_harj:
            lg,_=chtenie.zagruzit('lgbm',tag,h,bez_signala=True)
            if tag=='T2019':lg=lg.loc[lg.date.dt.year.eq(2019)]
            p=p.merge(lg[['ticker','date','f']],on=['ticker','date'],how='outer',validate='one_to_one').rename(columns={'f':'lg'})
            if p[['harj','lg']].isna().any().any():raise ValueError('Неполное сырое покрытие короткого горизонта')
            p['short']=.25*p.harj+.75*p.lg
        frames.append(p)
    out=pd.concat(frames,ignore_index=True)
    if out.duplicated(['ticker','date']).any():raise ValueError('Повтор сырого прогноза')
    return out


def prepare(period,h):
    return original_prepare(period,h).assign(period_tag=period)


def forecast(rows,h,n,sources=None):
    p=rows.reset_index(drop=True).copy();period=p.period_tag.iloc[0]
    known=status_forecast(p,h,44)
    term=known['add_W75'].to_numpy()
    base=.25*p.f_harj.to_numpy()+.75*p.B.to_numpy()
    p['baseline']=base;p['price']=known.price
    p['price_date']=known.price_date
    p['projected_date']=p.date+pd.offsets.BDay(h)
    corrected={rule:base.copy() for rule in RULES[n]}
    if h==22:
        get=lambda hh,only=False:raw(period,hh,only) if sources is None else sources[hh,only]
        if n in (45,46):
            short=p[['ticker','date']].merge(get(5)[['ticker','date','short']],on=['ticker','date'],how='left',validate='one_to_one')
            if short.short.isna().any():raise ValueError('Нет текущего сырого h5')
            f5=short.short.to_numpy()
            if n==45:weights={rule:np.exp(-17/tau) for rule,tau in [('T22',22),('T63',63),('T252',252)]}
            else:
                one=p[['ticker','date']].merge(get(1)[['ticker','date','short']],on=['ticker','date'],how='left',validate='one_to_one')
                if one.short.isna().any():raise ValueError('Нет текущего сырого h1')
                x=abs(np.log(one.short.to_numpy()/f5))
                weights={'EXP':np.exp(-x),'INV':1/(1+x),'SQUARED':np.exp(-x*x)}
            for rule,w in weights.items():corrected[rule]=np.exp((1-w)*np.log(base)+w*np.log(f5))
        else:
            market=get(5,True).merge(get(22,True),on=['ticker','date'],how='inner',suffixes=('_5','_22'),validate='one_to_one')
            market['relative']=np.log(market.harj_5/market.harj_22)
            daily=market.groupby('date').relative.agg(['median','count'])
            aligned=p[['date']].merge(daily,on='date',how='left',validate='many_to_one')
            if aligned['count'].lt(12).any() or aligned['count'].isna().any():raise ValueError('Нет текущего рыночного покрытия12')
            for rule,c in [('C05',.5),('C10',1),('C20',2)]:corrected[rule]=base*np.exp(np.clip(c*aligned['median'].to_numpy(),-np.log(2),np.log(2)))
    for rule in RULES[n]:
        p[f'add_{rule}']=term
        p[f'H{n}_{rule}']=corrected[rule]+term
    return p


def prove_future(rows,h,n,cutoff):
    status_prove(rows,h,44,cutoff)
    original=forecast(rows,h,n)
    other=rows.copy();other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B','f_harj']]*=7
    sources={}
    for hh,only in ((1,False),(5,False),(5,True),(22,True)):
        item=raw(rows.period_tag.iloc[0],hh,only).copy()
        cols=[c for c in ('harj','lg','short') if c in item]
        item.loc[item.date.gt(cutoff),cols]*=3
        sources[hh,only]=item
    altered=forecast(other,h,n,sources)
    cols=[f'H{n}_{r}' for r in RULES[n]];mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
