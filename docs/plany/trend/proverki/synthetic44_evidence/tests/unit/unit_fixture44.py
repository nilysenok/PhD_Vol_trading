"""Synthetic unit boundary, no IO except explicitly selected code imports."""
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
SOURCE=Path(os.environ.get('UNIT44_SOURCE',ROOT/'scripts/trend')).resolve()


class Overlay(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        candidate=SOURCE/(fullname+'.py')
        if '.' not in fullname and candidate.is_file():
            return importlib.util.spec_from_file_location(fullname,candidate)
        return None


if os.environ.get('UNIT44_SOURCE'):
    sys.meta_path.insert(0,Overlay())
sys.path.insert(0,str(SOURCE))
sys.path.append(str(ROOT/'scripts/trend'))
import cel_dannye as D

BOUNDARY=np.datetime64('2015-01-20','D')


def bar(close,days,calendar):
    c=np.asarray(close,float);days=np.asarray(days,dtype='datetime64[D]')
    return SimpleNamespace(c=c,o=c.copy(),h=c*1.01,l=c*.99,day=days,
        days=days.copy(),didx=np.arange(len(c)),cal=np.searchsorted(calendar,days),
        fown=np.ones(len(c),np.int8),fmkt=np.ones(len(c),np.int8),
        v=np.ones(len(c)),rc=None,ro=None,div=None,cm=None,xc=None)


def synthetic_market():
    global_days=pd.bdate_range('2014-01-01','2015-01-21').values.astype('datetime64[D]')
    pre=pd.bdate_range('2014-01-01','2014-12-18').values.astype('datetime64[D]')
    own_days=np.r_[pre,np.array(['2015-01-20','2015-01-21'],dtype='datetime64[D]')]
    own_close=np.r_[np.linspace(.005,.0071,len(pre)),.79,.80]
    daily={};h4={}
    for t in D.TICKERS:
        days,c=(own_days,own_close) if t=='IRAO' else (global_days,np.ones(len(global_days))*100)
        daily[t]=bar(c,days,global_days);h4[t]=bar(c,days,global_days)
    mk=SimpleNamespace(bars={'D':daily,'H4':h4},cal={'D':global_days,'H4':global_days},
        rate=pd.Series(0.,index=pd.date_range('2013-12-31','2015-01-21')),
        ref={'own':{t:(b.days,b.c) for t,b in daily.items()}},ev=None,
        mode='razrabotka',last=pd.Timestamp('2015-01-21'))
    return mk


def long_IRAO_states(mk):
    return {t:(np.ones(len(b.c),bool) if t=='IRAO' else np.zeros(len(b.c),bool),
               np.ones(len(b.c))) for t,b in mk.bars['H4'].items()}


def cross_held_close(b,s):
    effective=np.asarray(s,float)*(1 if b.cm is None else b.cm)
    prior=np.r_[0.,effective[:-1]]
    era=b.day>=BOUNDARY
    crosses=np.r_[False,era[1:]!=era[:-1]]
    return crosses & (prior!=0)
