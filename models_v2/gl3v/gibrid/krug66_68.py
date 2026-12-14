"""Оценка только зафиксированных на валидации формул."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from . import metr, puti, znach
from .select66 import signal, CARD, HS, ROOT
from .state66 import source, design, BASE, KEY
from .svod_reestrov import POP_COLS, OTK_COLS, novye_otkrytiya

DATA = puti.REPO/'data/regen/gl3v_gibrid'
YEARS = {'full':(2017,2025), 'full_bez2022':(2017,2025),
         'T2019':(2019,2019), 'extended':(2017,2026)}


def read_inputs(period,h):
    path = DATA/'krug_44'/f'H44_W75_{period}_h{h}.parquet'
    p = pd.read_parquet(path)
    out = p[KEY+['tp','rv','f_harj']].copy().reset_index(drop=True)
    out['baseline'] = (.25*p.f_harj+.75*p.B).to_numpy()
    out['baseline_reference'] = p.H44_W75.to_numpy()
    np.testing.assert_allclose(out.baseline+p.add_W75.to_numpy(),out.baseline_reference,
                               atol=1e-15,rtol=1e-14)
    return out, path


def forecast(frame,x,name,model):
    p = frame.copy()
    p['observed'] = x.observed
    p['S'] = signal(x,model).where(np.isfinite(x[BASE]).all(axis=1))
    p[name] = p.baseline_reference + .5*(p.S.fillna(p.baseline)-p.baseline)
    if not (p[name].gt(0)&np.isfinite(p[name])).all():
        raise ValueError('Некорректный прогноз')
    return p


def check_past(p,raw,name,model,cutoff):
    mask = p.date.le(cutoff)
    keys = p.loc[mask,KEY].reset_index(drop=True)
    # Отсечь и сами наблюдения текущей даты.
    early = design(raw[raw.date.lt(cutoff)],keys)
    f = forecast(p.loc[mask].reset_index(drop=True),early,name,model)
    np.testing.assert_array_equal(p.loc[mask,name].to_numpy(),f[name].to_numpy())


def evaluate(frame,name,h,period,rows):
    for tag in [period]+(['full_bez2022'] if period=='full' else []):
        g = frame if tag==period else frame.loc[frame.date.dt.year.ne(2022)]
        key = dict(h=h,period=tag,pravilo=name)
        value = metr.m17(g,name,YEARS[tag])
        delta = value-metr.m17(g,'baseline_reference',YEARS[tag])
        rows['REZ'].append(dict(**key,m17=value,delta_vs_H44_W75=delta,n=len(g)))
        rows['ZNACH'].append(dict(**key,**znach.protiv_harj(g,name,h,YEARS[tag])))
        err = g[name]-g.rv
        rows['RMSE_MAE'].append(dict(**key,rmse=np.sqrt((err**2).mean()),mae=err.abs().mean()))
    key = dict(h=h,period=period,pravilo=name)
    for year,g in frame.groupby(frame.date.dt.year):
        rows['PO_GODAM'].append(dict(**key,year=year,m17=metr.m17(g,name,(year,year))))
    for ticker,g in frame.groupby('ticker'):
        rows['PO_BUMAGAM'].append(dict(**key,ticker=ticker,qlike=metr.qlike(g[name],g.rv).mean()))


def registry(n,selected,scores):
    rows = []
    for period in ('full','T2019'):
        for r in selected[period]['validation']:
            rows.append(dict(h=r['h'],period='val'+str(selected[period]['validation_year']),
                             pravilo=f"H{n}_"+r['spec'],m17=r['m17']))
    pop = pd.concat([pd.DataFrame(rows),scores],ignore_index=True).rename(columns={'h':'gorizont'})
    pop = pop.assign(nomer=range(1,len(pop)+1),krug=n,kartochka=f'K{n+3}',
                     pometka='выбор S по ранней валидации, семейство после просмотра full')
    opened = pop.loc[pop.period.isin(['full','T2019'])].assign(vid='основное')
    otk = novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    return {f'POPYTKI_k{n}':pop[POP_COLS],f'OTKRYTIYA_k{n}':otk}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=range(66,72))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    n = args.n
    doc, data = ROOT/f'krug_{n}', DATA/f'krug_{n}'
    name = f'H{n}_V'
    selected = json.loads((doc/'SELECTION.json').read_text())
    from .select69 import digest
    expected = digest() if n>=69 else hashlib.sha256(CARD.read_bytes()).hexdigest()
    if selected['card_sha256'] != expected:
        raise ValueError('Изменена карточка')
    if not args.check and (doc/'REZ.csv').exists():
        raise FileExistsError('Используйте --check')
    data.mkdir(exist_ok=True,parents=True)
    rows = {k:[] for k in ('REZ','ZNACH','RMSE_MAE','PO_GODAM','PO_BUMAGAM','COVERAGE')}
    for period in ('full','T2019','extended'):
        tag = 'T2019' if period=='T2019' else 'full'
        raw = source(dict(full='2025-12-31',T2019='2019-12-31',extended='2026-02-03')[period])
        for h in HS:
            base,path = read_inputs(period,h)
            model = selected[tag]['models'][str(h)]
            x = design(raw,base[KEY])
            p = forecast(base,x,name,model)
            check_past(p,raw,name,model,pd.Timestamp('2019-06-03' if tag=='T2019' else '2022-01-21'))
            rows['COVERAGE'].append(dict(period=period,h=h,n=len(p),fallback=p.S.isna().sum(),
                                         source_hash=hashlib.sha256(path.read_bytes()).hexdigest()))
            dest = data/f'{name}_{period}_h{h}.parquet'
            if args.check:
                pd.testing.assert_frame_equal(pd.read_parquet(dest),p,check_exact=True)
            else:
                p.to_parquet(dest,index=False)
            evaluate(p,name,h,period,rows)
    dm = znach.s_holm([r for r in rows['ZNACH'] if r['period']!='extended'])
    ext = pd.DataFrame([r for r in rows['ZNACH'] if r['period']=='extended'])
    ext['p2_holm3'] = znach.holm(ext.p2)
    rows['ZNACH'] = pd.concat([pd.DataFrame(dm),ext],ignore_index=True)
    tables = {k:pd.DataFrame(v) for k,v in rows.items()}
    tables.update(registry(n,selected,tables['REZ']))
    for k,t in tables.items():
        dest = doc/f'{k}.csv'
        if args.check:
            pd.testing.assert_frame_equal(pd.read_csv(dest),t,check_dtype=False,rtol=1e-10,atol=1e-12)
        else:
            t.to_csv(dest,index=False)
    print(tables['REZ'].pivot(index='period',columns='h',values='m17'))


if __name__=='__main__':
    main()
