"""Общий протокол для новых прогнозов с базой H44_W75."""
import hashlib

import numpy as np
import pandas as pd

from . import znach
from .krug66_68 import registry, DATA, ROOT, evaluate, read_inputs, HS
from .svod_reestrov import POP_COLS, OTK_COLS, novye_otkrytiya


def write_csv(path, frame, check):
    if check:
        saved = pd.read_csv(path)
        pd.testing.assert_frame_equal(saved,frame.reset_index(drop=True),check_dtype=False,
                                      rtol=1e-10,atol=1e-12)
    else:
        frame.to_csv(path,index=False,mode='x')


def register(n,scores,note):
    pop = scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),
            krug=n,kartochka={407:'K410R',421:'K424R',439:'K442R',453:'K456R',499:'K502R',500:'K503R'}.get(n,f'K{n+3}'),pometka=note)
    opened = pop.loc[pop.period.isin(['full','T2019'])].assign(vid='основное')
    otk = novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    return {f'POPYTKI_k{n}':pop[POP_COLS],f'OTKRYTIYA_k{n}':otk}


def tables(rows):
    test = rows.pop('ZNACH')
    dm = znach.s_holm([r for r in test if r['period']!='extended'])
    ext = pd.DataFrame([r for r in test if r['period']=='extended'])
    for _,g in ext.groupby('pravilo'):
        ext.loc[g.index,'p2_holm3'] = znach.holm(g.p2)
    result = {k:pd.DataFrame(v) for k,v in rows.items()}
    result['ZNACH'] = pd.concat([pd.DataFrame(dm),ext],ignore_index=True)
    return result


def run(n,check,rules,calculate,note,selected=None):
    doc,data = ROOT/f'krug_{n}',DATA/f'krug_{n}'
    if n>=588:
        from . import compact588
        if DATA!=compact588.DATA or ROOT!=compact588.DOCS:
            raise ValueError('Storage roots')
        compact588.guard(n,check,create=True)
        tokens = compact588.registry(n) if check else {}
    else:
        doc.mkdir(exist_ok=True)
        data.mkdir(exist_ok=True)
    if 519<=n<588:
        from . import compact519
        if not check and any(data.iterdir()):
            raise FileExistsError(data)
    if n<588 and not check and ((doc/'REZ.csv').exists() or any(data.glob('*.parquet'))):
        raise FileExistsError('Уже есть результаты, повторять с --check')
    rows = {k:[] for k in ('REZ','ZNACH','RMSE_MAE','PO_GODAM','PO_BUMAGAM','COVERAGE')}
    for period in ('full','T2019','extended'):
        for h in HS:
            base,path = read_inputs(period,h)
            produced = calculate(base.copy(),period,h,n)
            if set(produced)!=set(rules):
                raise ValueError('Нарушена карточка')
            if n>=588:
                tag = f'{period}_h{h}'
                if not check:
                    for p in produced.values():
                        pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
                    tokens[tag] = compact588.write_group(n,period,h,produced)
                restored = compact588.read_group(n,period,h,tokens[tag])
                for key in produced:
                    if compact588.logical(restored[key]) != compact588.logical(produced[key]):
                        raise ValueError('Round-trip mismatch')
                del restored
            for rule,p in produced.items():
                name = f'H{n}_{rule}'
                pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
                if not (p[name].gt(0)&np.isfinite(p[name])).all():
                    raise ValueError('Некорректный прогноз')
                rows['COVERAGE'].append(dict(period=period,h=h,pravilo=name,n=len(p),
                        changed=int(p[name].ne(p.baseline_reference).sum()),
                        source_hash=hashlib.sha256(path.read_bytes()).hexdigest()))
                dest = data/f'{name}_{period}_h{h}.parquet'
                if n>=588:
                    evaluate(p,name,h,period,rows)
                    continue
                if n>=519 and not check:
                    compact519.write(dest,p)
                elif check:
                    saved = compact519.read(dest) if n>=519 else pd.read_parquet(dest)
                    pd.testing.assert_frame_equal(saved,p,check_exact=True)
                else:
                    p.to_parquet(dest,index=False,compression='zstd' if n>=438 else 'snappy')
                evaluate(p,name,h,period,rows)
    if n>=588 and not check:
        compact588.publish(n,tokens)
        compact588.guard(n,True)
    result = tables(rows)
    result.update(register(n,result["REZ"],note) if selected is None else registry(n,selected,result["REZ"]))
    for k,t in result.items():
        write_csv(doc/f'{k}.csv',t,check)
    print(result['REZ'].pivot(index=['period','pravilo'],columns='h',values='m17'))
