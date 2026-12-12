"""Дополнение К39–41: замороженное продление до 03.02.2026."""
import argparse
import hashlib
import re
import numpy as np
import pandas as pd
from . import chtenie,metr,puti,znach
from .krug36_core import KEY,NAMES,load,predict as blend,RULES
from .krug37 import inputs
from .krug38_core import predict as calibrated
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya


def harj2026(h):
    root=puti.HARJ_ROOT/'ryady_2026'
    expected=dict(re.findall(r'(HARJ_\S+\.parquet) — ([0-9a-f]{64})',(root/'README.md').read_text()))
    frames=[]
    for name in NAMES:
        path=root/f'HARJ_{name}_Y2026_h{h}.parquet'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected.get(path.name):
            raise ValueError(f'Некорректный хеш {path.name}')
        p=pd.read_parquet(path)
        if p[['date','tp']].max().max()>pd.Timestamp('2026-02-03'):
            raise ValueError('Граница продления')
        frames.append(p)
    a,b=frames
    pd.testing.assert_frame_equal(a[KEY],b[KEY])
    return a.assign(A=a.f,B=b.f,f_harj=b.f)


def source(round_n,h):
    y=harj2026(h)
    if round_n==36:
        p,_=load('full',h)
    else:
        p=inputs('full',h)
        lg,_=chtenie.zagruzit('lgbm','Y2026',h,bez_signala=True)
        y=y.loc[y.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
        lg=lg.loc[lg.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
        pd.testing.assert_frame_equal(y[KEY],lg[KEY],check_dtype=False)
        y=y.assign(A=(y.A+y.B)/2,B=lg.f)
    out=pd.concat([p,y],ignore_index=True).loc[lambda t:t.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
    if out[['date','tp']].max().max()>pd.Timestamp('2026-02-03') or out.duplicated(['ticker','date']).any():
        raise ValueError('Граница или повтор продлённого ряда')
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round',type=int,choices=(36,37,38))
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    n=args.round
    doc=puti.REPO/f'docs/plany/gibrid/krug_{n}'
    data=puti.REPO/f'data/regen/gl3v_gibrid/krug_{n}'
    path=doc/'EXTENDED.csv'
    if not args.check and path.exists():raise FileExistsError('Продление уже открыто')
    rows=[];tests=[]
    for h in (1,5,22):
        p=source(n,h)
        rules=('U',) if n==36 else (RULES if n==37 else ('SIGN','TAIL','CROSS'))
        for rule in rules:
            name='H36' if n==36 else f'H{n}_{rule}'
            p[name]=blend(p,rule) if n!=38 else calibrated(p,rule)
            value=metr.m17(p,name,(2017,2026))
            rows.append(dict(h=h,period='extended',pravilo=name,m17=value,n=len(p),rmse=float(np.sqrt(np.mean((p[name]-p.rv)**2))),mae=float(np.mean(abs(p[name]-p.rv)))))
            tests.append(dict(h=h,period='extended',pravilo=name,**znach.protiv_harj(p,name,h,(2017,2026))))
            out=p[KEY+['A','B',name]].assign(loss=metr.qlike(p[name],p.rv))
            dest=data/f'{name}_extended_h{h}.parquet'
            if args.check:pd.testing.assert_frame_equal(pd.read_parquet(dest),out)
            else:out.to_parquet(dest,index=False)
    scores=pd.DataFrame(rows)
    dm=pd.DataFrame(tests)
    for _,g in dm.groupby('pravilo'):dm.loc[g.index,'p2_holm3']=znach.holm(g.p2)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=n,kartochka=f'K{n+3}E',pometka='продление по заранее записанному дополнению')
    tables={'EXTENDED':scores,'EXTENDED_DM':dm,f'POPYTKI_k{n}ext':pop[POP_COLS],f'OTKRYTIYA_k{n}ext':pd.DataFrame(columns=OTK_COLS)}
    for name,t in tables.items():
        dest=doc/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(dest),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(dest,index=False)
    # Separate leaf used by the cumulative ledger, with existing round directory unchanged.
    leaf=doc/'extension'
    if not args.check:
        leaf.mkdir(exist_ok=True)
        (leaf/'OTCHET.md').write_text('Продление по03.02.2026: EXTENDED.csv в родительском каталоге. Правила прежние, выбора по результатам нет.\n')
        for name in (f'POPYTKI_k{n}ext',f'OTKRYTIYA_k{n}ext'):
            tables[name].to_csv(leaf/f'{name}.csv',index=False)
    print(scores.to_string(index=False),flush=True)


if __name__=='__main__':main()
