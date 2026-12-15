"""K565 synthetic feature kernel: directed coherence across session halves."""
import numpy as np
import pandas as pd
from .krug513_515 import BREAK

W = ['halves_donors','early_coverage','late_coverage','own_early','own_late',
     'peer_early','peer_late','early_product','late_product','symmetric_cross']
X = 'directed_halves'
OK = 'halves_ready'
COLUMNS = W+[X,OK]


def _intervals(bars):
    stamp=pd.DatetimeIndex(bars.timestamp)
    close=bars.close.to_numpy(float)
    if (stamp.hasnans or not stamp.is_unique or not stamp.is_monotonic_increasing
            or not np.isfinite(close).all() or (close<=0.).any()):
        raise ValueError('invalid bars')
    regular=((stamp[1:]-stamp[:-1])==pd.Timedelta(minutes=10))&(
        stamp[1:].normalize()==stamp[:-1].normalize())
    return pd.Series(np.log(close[1:]/close[:-1])[regular],
        index=pd.MultiIndex.from_arrays([stamp[:-1][regular],stamp[1:][regular]],names=['begin','end']))


def _direction(values,mask):
    counts=mask.sum(axis=0)
    selected=np.where(mask,values,0.)
    energy=np.sum(selected*selected,axis=0)
    denominator=np.sqrt(counts*energy)
    return np.divide(selected.sum(axis=0),denominator,out=np.zeros(len(counts)),where=denominator>0.)


def features(raw,bars_by_name):
    """Return features on u; other dates never determine the peer roster on u."""
    if (not raw.index.equals(pd.RangeIndex(len(raw))) or raw.duplicated(['ticker','date']).any()
            or raw[['ticker','date']].isna().any().any()
            or not raw.date.dt.normalize().equals(raw.date)):
        raise ValueError('raw keys')
    names=sorted(raw.ticker.unique())
    if set(names)!=set(bars_by_name):raise ValueError('ticker inputs')
    # Each input series is unique by exact consecutive endpoints. Unioning them
    # aligns intervals without forward fill, compression or pairwise row products.
    panel=pd.concat({name:_intervals(bars_by_name[name]) for name in names},axis=1).sort_index()
    result=pd.DataFrame(0.,index=raw.index,columns=COLUMNS)
    if panel.empty:return result
    first=panel.index.get_level_values('begin')
    day=first.normalize()
    positions={d:ix for d,ix in pd.Series(np.arange(len(panel)),index=day).groupby(level=0,sort=False)}
    roster=raw.groupby('date',sort=False).indices
    for date,rows in roster.items():
        if date not in positions:continue
        matrix=panel.iloc[positions[date].to_numpy()].to_numpy()
        for row in rows:
            name=raw.ticker.iloc[row]
            if name=='IRAO' and date==BREAK:continue
            own=names.index(name)
            observed=np.flatnonzero(np.isfinite(matrix[:,own]))
            half=len(observed)//2
            if half<2:continue
            early=matrix[observed[:half]];late=matrix[observed[-half:]]
            keep=np.ones(len(names),bool);keep[own]=False
            if date==BREAK and 'IRAO' in names:keep[names.index('IRAO')]=False
            peers=np.flatnonzero(keep)
            e=early[:,peers];l=late[:,peers]
            emask=np.isfinite(e);lmask=np.isfinite(l)
            ne=emask.sum(axis=0);nl=lmask.sum(axis=0)
            good=(ne>=2)&(nl>=2)
            if good.sum()<2:continue
            ei=_direction(np.broadcast_to(early[:,[own]],e.shape),emask)
            li=_direction(np.broadcast_to(late[:,[own]],l.shape),lmask)
            ej=_direction(e,emask);lj=_direction(l,lmask)
            means=np.column_stack([ne/half,nl/half,ei,li,ej,lj,ei*ej,li*lj,ej*li+ei*lj,ej*li-ei*lj])[good].mean(axis=0)
            result.loc[row,W+[X,OK]]=[good.sum()/16.,*means,1.]
    return result
