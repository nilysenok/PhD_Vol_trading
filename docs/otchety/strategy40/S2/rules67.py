"""Intraday common stock clock; isolated background delay."""
import numpy as np
from market import changes, others, residuals

PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCDS')]


def rules(p):
    x,y,m,n,ok=changes(p)
    scores=dict(A=x-m,B=x-others(y,ok),C=x-n,D=x,S=x-others(x,ok))
    return residuals(p,scores,ok,x<0)
