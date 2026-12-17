"""Signed native-label DATE projection, not the general civil target law."""
import numpy as np


def targets(dates,origins,h,end):
    if h not in (1,5,22):raise ValueError('HORIZON')
    result=np.full((len(origins),17),np.datetime64('NaT','D'))
    for i,raw in enumerate(dates):
        axis=raw[raw<=end]
        if not len(axis):continue
        origin=np.searchsorted(axis,origins,side='left')
        inside=origin<len(axis)
        present=np.zeros(len(origins),bool)
        present[inside]=axis[origin[inside]]==origins[inside]
        known=present & (origin+h<len(axis))
        result[known,i]=axis[origin[known]+h]
    return result
