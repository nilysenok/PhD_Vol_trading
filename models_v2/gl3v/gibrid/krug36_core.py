"""К39: замороженная пара HAR-J, отдельный протокол2019."""
import hashlib
import re
from pathlib import Path
import numpy as np
import pandas as pd
from . import metr, puti

SOURCE=puti.REPO.parent/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady'
DOC=puti.REPO/'docs/plany/gibrid/krug_36'
DATA=puti.REPO/'data/regen/gl3v_gibrid/krug_36'
NAMES=('K11.Jl15','K14.L6250.J5-6-8-10-12.W62.U125')
KEY=['ticker','date','tp','rv']
RULES=('U','L','G')


def load(period,h):
    hashes=dict(re.findall(r'(HARJ_\S+\.parquet) — ([0-9a-f]{64})',(SOURCE/'README.md').read_text()))
    frames=[]
    manifest=[]
    for name in NAMES:
        filename=f'HARJ_{name}_{"T2019_" if period=="T2019" else ""}h{h}.parquet'
        path=SOURCE/filename
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes.get(filename)!=digest:
            raise ValueError(f'Несовпадениеsha256: {filename}')
        p=pd.read_parquet(path)
        if p.duplicated(['ticker','date']).any() or p[['date','tp']].max().max()>pd.Timestamp('2026-02-27'):
            raise ValueError('Ключи/границы входа')
        if (p.f<=0).any() or not np.isfinite(p.f).all():
            raise ValueError('Некорректный прогноз')
        frames.append(p)
        manifest.append(dict(path=str(path),sha256=digest,h=h,period=period))
    a,b=frames
    if period=='T2019':
        pd.testing.assert_frame_equal(a[KEY+['rol']],b[KEY+['rol']])
        if not a.step.eq(2019).all() or not b.step.eq(2019).all():
            raise ValueError('Неверный якорь отдельного теста')
    else:
        pd.testing.assert_frame_equal(a[KEY],b[KEY])
    return a.assign(A=a.f,B=b.f,f_harj=b.f),manifest


def predict(p,rule):
    if rule=='U':return (p.A+p.B)/2
    if rule=='L':return np.sqrt(p.A*p.B)
    if rule=='G':return 2/(1/p.A+1/p.B)
    raise ValueError(rule)


def select():
    rows=[]
    manifest=[]
    for h in (1,5,22):
        p,m=load('T2019',h);manifest+=m
        p=p.loc[p.rol.eq('val2018')&p.date.dt.year.eq(2018)&p.tp.le('2018-12-31')&p.rv.gt(0)].copy()
        for rule in RULES:
            p['estimate']=predict(p,rule)
            rows.append(dict(h=h,rule=rule,m17=metr.m17(p,'estimate',(2018,2018)),n=len(p),max_tp=str(p.tp.max().date())))
    table=pd.DataFrame(rows)
    sums=table.groupby('rule').m17.sum()
    winner=min(RULES,key=lambda r:sums[r])
    artifact={'rule':winner,'validation_sums':{r:float(sums[r]) for r in RULES},'full_rule':'U',
              'card_sha256':hashlib.sha256((DOC.parent/'kartochki/K39_krug36.md').read_bytes()).hexdigest(),
              'manifest':manifest}
    return artifact,table
