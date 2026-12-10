"""C103 closed-label per-ticker estimators; no pooling or fallbacks."""
import numpy as np
import pandas as pd


def fit_ols(samples,current_hour,signal_time,columns,window=252):
    """Purge by both label end and strict start-of-current-hour lag."""
    eligible = samples[(samples.label_end<current_hour)&(samples.label_end<signal_time)]
    if 'features_defined' in eligible:
        eligible = eligible[eligible.features_defined]
    data = eligible.tail(window)
    n,p = len(data),len(columns)+1
    journal = dict(fit_time=signal_time,label_end_max=data.label_end.max(),
        n=n,rank=0,coef=None,reason='fewer_than120',
        first_sample=data.index.min() if n else None,last_sample=data.index.max() if n else None)
    if n<120:
        return None,journal
    X = np.column_stack([np.ones(n),data[columns].to_numpy(float)])
    y = data.y.to_numpy(float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        journal['reason'] = 'nonfinite_xy'
        return None,journal
    coefficient,_,rank,_ = np.linalg.lstsq(X,y,rcond=1e-12)
    journal.update(rank=int(rank),reason='rank_deficient')
    if rank<p:
        return None,journal
    if not np.isfinite(coefficient).all():
        journal['reason'] = 'nonfinite_coef'
        return None,journal
    journal.update(coef=coefficient.tolist(),reason='valid')
    return coefficient,journal


def bernoulli(experiences,signal_time,window=60):
    finished = [x for x in experiences if x['label_end']<signal_time]
    selected = finished[-int(window):]
    if len(selected)<30:
        return None,dict(n=len(selected),reason='fewer_than30',label_end_max=
            max([x['label_end'] for x in selected],default=pd.NaT))
    return (sum(x['win'] for x in selected)+1)/(len(selected)+2),dict(
        n=len(selected),reason='valid',label_end_max=max(x['label_end'] for x in selected))
