"""K504. Necessary conditions on three classes, never export a forecast."""
import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd
import numpy as np
from .g005_outputs import ROOT,DATA
from .krug1 import CELI
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya

KEY = ['ticker','date','tp','rv']
DOC = ROOT/'krug_501'


def validate(p):
    for d in ['date','tp']:
        if p.duplicated(['ticker',d]).any() or p[d].isna().any():
            raise ValueError('Ключи')
    if not (p.ticker.nunique()==17 and p.ticker.notna().all() and p.date.lt(p.tp).all()):
        raise ValueError('Состав и даты')
    positive(p.rv)


def positive(x):
    if not (np.isfinite(x)&(x>0)).all():
        raise ValueError('Масштаб')


def align(p,raw,name):
    pd.testing.assert_frame_equal(p[KEY],raw[KEY],check_exact=True)
    y = raw[name].to_numpy()
    positive(y)
    return y


def intervals(p,period,h,roster):
    f = p.H152_P22.to_numpy()
    positive(f)
    low,high = f.copy(),f.copy()
    if len(roster)!=1053 or not roster.pravilo.is_unique:
        raise ValueError('Полнота пула')
    for n,name in roster.itertuples(index=False,name=None):
        path = DATA/f'krug_{n}/{name}_{period}_h{h}.parquet'
        y = align(p,pd.read_parquet(path,columns=KEY+[name]),name)
        np.minimum(low,y,out=low)
        np.maximum(high,y,out=high)
    yield 'POOL',low,high
    yield 'ADD',f,np.full(len(f),np.inf)
    u = p.M*(p.w*p.f_harj+(1-p.w)*p.L)
    a,b = (p.C*(u/2+p.D)).to_numpy(),(p.C*(2*u+p.D)).to_numpy()
    np.testing.assert_allclose(f,p.C*(u+p.D),rtol=1.e-12,atol=0.)
    if not ((a<=f)&(f<=b)).all():
        raise ValueError('Опора вне интервала')
    yield 'BAND',a,b


def aggregate(p,lo,hi):
    positive(lo)
    if not (lo<=hi).all():
        raise ValueError('Границы')
    y = p.rv.to_numpy()
    loss = np.zeros(len(y))
    for mask,edge in ((y<lo,lo),(y>hi,hi)):
        z = y[mask]/edge[mask]
        loss[mask] = z-1-np.log(z)
    if not np.isfinite(loss).all() or loss.min() < -1.e-14:
        raise ValueError('Потери')
    by = p.assign(loss=np.maximum(loss,0.)).groupby('ticker').loss.agg(['mean','size'])
    return by,by['mean'].mean()


def results():
    roster = pd.read_csv(ROOT/'review_500/arch/long.csv',usecols=['n','pravilo']).drop_duplicates()
    scores,papers = [],[]
    for period in ('full','T2019'):
        for h in (1,5,22):
            p = pd.read_parquet(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet')
            validate(p)
            for tag,lo,hi in intervals(p,period,h,roster):
                name = 'LB501_'+tag
                by,value = aggregate(p,lo,hi)
                for t,m,count in by.itertuples():
                    papers.append((period,h,name,t,m,count))
                target = CELI[period,h]
                scores.append((period,h,name,value,target,value-target,
                               value-target>1.e-10,len(p),True))
    scores = pd.DataFrame(scores,columns='period h pravilo m17 target gap blocked n diagnostic_only'.split())
    papers = pd.DataFrame(papers,columns='period h pravilo ticker lower_bound n'.split())
    pop = scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),
        krug=501,kartochka='K504',pometka='границы классов, только диагностика')
    openings = novye_otkrytiya(pop.assign(vid='диагностическая нижняя граница'),
                                pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    return dict(REZ=scores,PO_BUMAGAM=papers,POPYTKI_k501=pop[POP_COLS],OTKRYTIYA_k501=openings)


def main(check):
    repo = ROOT.parents[2]
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=repo).strip()
    if repo.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current')!=b'gl3-v-gibrid':
        raise ValueError('Ветка')
    for file in ('kartochki/K504_krug501.md','review_500/arch/REVIZIYA.md',
                 'review_500/arch/long.csv','deep_500/ANALIZ.md'):
        path = ROOT/file
        if git('show','HEAD:'+str(path.relative_to(repo)))!=path.read_bytes().strip():
            raise ValueError(file)
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_bound501.py'],check=True)
    DOC.mkdir(exist_ok=True)
    if not check and (DOC/'REZ.csv').exists():
        raise FileExistsError('Повтор только с --check')
    for name,d in results().items():
        path = DOC/(name+'.csv')
        text = d.to_csv(index=False)
        if check:
            if text!=path.read_text():
                raise ValueError(name)
        else:
            with path.open('x') as out:
                out.write(text)
    print('18 + 306 PASS')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
