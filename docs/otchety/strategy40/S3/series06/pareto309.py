"""Descriptive envelopes of the already published rounded metrics."""
import numpy as np
import pandas as pd

GOALS = ['sharpe','ret','dd','wr']


def envelope(df,fields=GOALS):
    values = df[fields].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    def dominated(v):
        return ((values>=v).all(1)&(values>v).any(1)).any()
    return df.loc[[not dominated(v) for v in values]]


def boundaries(all_books):
    keep = all_books[all_books.current].copy()
    keep['weak'] = keep[['equal_early','equal_late','equal_k1_early','equal_k1_late']].min(axis=1)
    keep['passes_four'] = keep.targets & keep.sufficient
    keep['detection'] = -keep.negative
    full = envelope(keep)
    joint = envelope(keep[keep.passes_four],GOALS+['detection','weak'])
    print('## Достижимые сочетания в зарегистрированной разработке\n')
    print(f'Недоминируемых по четырём показателям {len(full)}. Среди проходящих уровни с достаточным охватом при добавлении частоты неудач и худшего выровненного преимущества к К0/К1 по частям {len(joint)}.\n')
    print('~~~')
    for s,book in [('все',keep),('достаточные с четырьмя',keep[keep.passes_four])]:
        print(s)
        for k in GOALS+['detection','weak']:
            winners=book.index[book[k]==book[k].max()]
            print(k,book[k].max(),len(winners),*winners[:12])
    print('~~~\n')
    return keep.assign(front_four=keep.index.isin(full.index),
                       front_six=keep.index.isin(joint.index))
