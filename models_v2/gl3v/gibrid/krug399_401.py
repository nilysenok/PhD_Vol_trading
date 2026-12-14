"""Проверка полей конкретной опубликованной версии плана."""
import subprocess
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .disclosure_read import read_date
from .meetings_index import ROOT
from .krug273_275 import plans, projected, warmup, source, run, K, regress


@lru_cache(None)
def details():
    def read(path):
        return pd.read_csv(path,keep_default_na=False,dtype={'id':str}).sort_values(
            ['year','id']).reset_index(drop=True)
    table = read(ROOT/'TEXT.csv')
    audit = read(ROOT.parent/'proverka/TEXT_PLAN_AUDIT.csv').rename(
        columns={'meeting_form':'form','record_date':'record'})
    pd.testing.assert_frame_equal(table,audit,check_exact=True)
    dates = table.record.map(read_date)
    if not dates.eq('').equals(table.record.eq('')):
        raise ValueError('Не разобрана дата')
    return table.assign(record=pd.to_datetime(dates))


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_notice399.py'],check=True)
    details()


def flags(p,e,info,n):
    cols = ['ticker','date']
    a = e.merge(info,on='id',how='left',validate='m:1',indicator=True)
    if not a._merge.eq('both').all() or (a.known>a.date).any():
        raise ValueError('Недоступная версия')
    a = a.merge(p,on=cols,how='inner',validate='m:1')
    if n==400:
        masks = [(a.PF-a.record).dt.days.eq(k) for k in (-1,0,1)]
    else:
        near = (a.PF-a.plan).dt.days.abs().le(1)
        if n==399:
            groups = [a.form.eq(v) for v in ['Очная','Заочная','']]
            if not np.stack(groups).any(axis=0).all():
                raise ValueError('Форма')
        elif n==401:
            groups = [a.повест,a.дивиденд,a[['выкуп','капитал','реорганиз']].any(axis=1)]
        else:
            raise ValueError(n)
        masks = [near & g.astype(bool) for g in groups]
    ix = pd.MultiIndex.from_frame(p[cols])
    return np.column_stack([ix.isin(pd.MultiIndex.from_frame(a.loc[m,cols]))
                            for m in masks]).astype(float)


def execute(n,check):
    rows = []
    def calculate(base,period,h,n):
        p = source(period,h)
        pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
        x = flags(projected(period,h),plans(),details(),n)
        rows.append([period,h,*x.sum(axis=0).astype(int)])
        return regress(p,x,n)
    run(n,check,[f'P{k}' for k in K],calculate,'поля собраний после full и 2019')
    out = ROOT.parent/f'krug_{n}/COVER.csv'
    text = pd.DataFrame(rows,columns=['period','h','x1','x2','x3']).to_csv(index=False)
    if check or out.exists():
        assert out.read_text()==text
    else:
        out.write_text(text)
