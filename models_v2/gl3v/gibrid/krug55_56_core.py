"""К58–59: выход за оболочку через прошлый ценовой риск."""
import numpy as np
import pandas as pd
from .krug39_41_core import EVENT,PRICE,prices
from .krug42_44_core import events,forecast as status_forecast
from .krug45_47_core import prepare
from .krug55_prices import floor_for_rows

RULES={55:('N5','N10','N22'),56:('N5','N10','N22')}


def forecast(rows,h,n,event=None,price=None):
    p=rows.reset_index(drop=True).copy()
    price=prices() if price is None else price
    known=status_forecast(p,h,44,event,price)
    base=.25*p.f_harj.to_numpy()+.75*p.B.to_numpy();term=known.add_W75.to_numpy()
    p['baseline']=base;p['baseline_reference']=known.H44_W75
    p['price']=known.price;p['price_date']=known.price_date;p['projected_date']=known.projected_date
    for rule in RULES[n]:
        window=int(rule[1:]);risk=floor_for_rows(p,price,window,n)
        floor=risk.risk_floor.to_numpy()
        corrected=np.where(np.isfinite(floor),np.maximum(base,floor),base)
        p[f'add_{rule}']=term;p[f'risk_floor_{rule}']=floor;p[f'risk_date_{rule}']=risk.risk_date
        p[f'H{n}_{rule}']=corrected+term
    return p


def prove_future(rows,h,n,cutoff):
    event=events().copy();price=prices().copy()
    original=forecast(rows,h,n,event,price)
    other=rows.copy();other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B','f_harj']]*=7
    event.loc[event.known.gt(cutoff),'dps']*=2
    event.loc[event.stop.gt(cutoff),'status']='otkloneno'
    price.loc[price.date.ge(cutoff),'close']*=3
    altered=forecast(other,h,n,event,price)
    cols=[f'H{n}_{r}' for r in RULES[n]];mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
