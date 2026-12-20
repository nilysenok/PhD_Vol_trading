"""Price comparisons only through yesterday. The rate feed carries a flag and a sign."""
import numpy as np
LIVE='ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,sign=d['ru'][i]
    if not known or (key not in 'DEF' and sign<=0):
        return out
    close=d['c'][i-6:i]
    full=d['fresh'][i-6:i].all(0)&(np.isfinite(close)&(close>0)).all(0)
    if full.sum()<9:
        return out
    owned=held[-1]
    pool=np.flatnonzero(full)
    pace=np.zeros((2,17))
    pace[:,pool]=(close[-1,pool]/close[[0,-2]][:,pool]).round(12)
    week,day=np.median(pace[:,pool],axis=1).round(12)
    usable=out&full&p.active
    if key in 'ADG':
        off=usable&~owned&((pace[0]<=week)|(key=='G'))
    elif key in 'BEI':
        off=usable&owned&(pace[1]<1)&((day>1)|(key=='I'))
    else:
        if owned.sum()>=3 or day<=1:
            return out
        weak=np.flatnonzero(usable&~owned&(pace[0]<=week))
        ok=full&~owned&~out&p.passed&p.active&(p.x==1)
        ok&=np.round(close[-1],12)>np.round(close[:-1],12).max(0)
        new=np.flatnonzero(ok&np.isin(np.arange(17),p.first[:3]))
        if not len(new) or not len(weak):
            return out
        off=weak[np.argmin(pace[0,weak])]
        if key!='J':
            out[new[0]]=True
            trace[new[0]]=2
    trace[off]=1
    out[off]=False
    return out
