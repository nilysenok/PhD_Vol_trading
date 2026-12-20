import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def calendar(table,cal,session,names,tax):
    import control_dev as c
    event = c.dv.events_by_ticker(table,cal)
    cash = np.zeros((2,*session.shape))
    for j,key in enumerate(names):
        if key not in event:
            continue
        t = np.flatnonzero(session[:,j])
        days = cal[t]
        e = event[key]
        dates,valid = c.dv.gap_index(days,e['cum'].to_numpy())
        ok = e.godna.eq(1)&e.announce.notna()&(e.announce<=e['cum'])
        for k,selected in enumerate((valid,valid&ok.to_numpy())):
            np.add.at(cash[k,:,j],t[dates[selected]],e.dps.to_numpy()[selected]*tax)
    return cash


def signals(t,o,h,l,c,k,d):
    out = {}
    ix = np.arange(len(t))
    for suffix,pay in [('',d),('2',np.zeros_like(d))]:
        mult = np.cumprod(1+pay/o)
        z = mult*c
        out['A'+suffix] = (t[50:],z[50:]>win(mult[:-1]*h[:-1],50).max(1)*(1+1e-12),
                           z[50:]<win(mult[:-1]*l[:-1],50).min(1)*(1-1e-12))
        paid = c+np.cumsum(pay)
        move = paid[18:]-np.median(win(paid[:-1],18),axis=1)
        band = .015*c[18:]+1e-12
        out['B'+suffix] = t[18:],(move>band)&(paid[18:]>paid[:-18]+1e-12),move < -band
        jump = k&(o<np.roll(c,1)-1e-12)&(o+pay>=np.roll(c,1)-1e-12)&(pay>0)
        jump[0] = False
        mark = np.maximum.accumulate(np.where(jump,ix,-1))
        clear = ~k|((mark<ix)&(c>h[mark.clip(min=0)]+1e-12))
        last = np.maximum.accumulate(np.where(clear,ix,-1))
        live = k&(mark<=last)
        out['C'+suffix] = t,live,~live
    return out
