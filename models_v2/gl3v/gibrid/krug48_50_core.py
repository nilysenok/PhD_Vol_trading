"""К51–53: фиксированные стрессовые переключения."""
import numpy as np
import pandas as pd
from .krug45_47_core import raw,prepare
from .krug39_41_core import EVENT,PRICE,prices
from .krug42_44_core import events,forecast as status_forecast,prove_future as status_prove

RULES={48:('R125','R150','R200'),49:('B50','B75','B90'),50:('A05','A10','A20')}


def forecast(rows,h,n,sources=None):
    p=rows.reset_index(drop=True).copy();period=p.period_tag.iloc[0]
    known=status_forecast(p,h,44);term=known.add_W75.to_numpy()
    base=.25*p.f_harj.to_numpy()+.75*p.B.to_numpy()
    p['baseline']=base;p['baseline_reference']=base+term
    p['price']=known.price;p['price_date']=known.price_date
    p['projected_date']=known.projected_date
    corrected={rule:base.copy() for rule in RULES[n]}
    if h==22:
        get=lambda hh,only=False:raw(period,hh,only) if sources is None else sources[hh,only]
        if n in (48,49):
            short=p[['ticker','date']].merge(get(5)[['ticker','date','short']],on=['ticker','date'],how='left',validate='one_to_one')
            if short.short.isna().any():raise ValueError('Нет текущего сырого h5')
            f5=short.short.to_numpy()
        if n==48:
            for rule,threshold in [('R125',1.25),('R150',1.5),('R200',2)]:
                corrected[rule]=np.where(f5/base>threshold,f5,base)
        else:
            market=get(5,True).merge(get(22,True),on=['ticker','date'],how='inner',suffixes=('_5','_22'),validate='one_to_one')
            market['relative']=np.log(market.harj_5/market.harj_22)
            market['broad']=(market.harj_5>market.harj_22).astype(float)
            daily=market.groupby('date').agg(median=('relative','median'),count=('relative','count'),breadth=('broad','mean'))
            aligned=p[['date']].merge(daily,on='date',how='left',validate='many_to_one')
            if aligned['count'].lt(12).any() or aligned['count'].isna().any():raise ValueError('Нет текущего рыночного покрытия12')
            if n==49:
                for rule,threshold in [('B50',.5),('B75',.75),('B90',.9)]:
                    corrected[rule]=np.where(aligned.breadth.to_numpy()>threshold,np.maximum(f5,base),base)
            else:
                stress=np.maximum(0,aligned['median'].to_numpy()-np.log(1.5))
                for rule,a in [('A05',.5),('A10',1),('A20',2)]:
                    corrected[rule]=base*np.exp(np.minimum(np.log(2),a*stress))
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
