"""C101 development-only central screen. Run from repository root.

Every evaluation appends a view record, including failed evaluations. Output
directory must be new: existing untracked research results are never replaced.
Expensive full admission checks are a separate step for surviving centres.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_dannye as D
import c_dvizhok as E
import c_ispolnenie as I
import c_pokazateli as P
import c_stress as ST
from c101_signals import NAMES, CENTRES, DESCRIPTIONS, signals, execute

WINDOW = (pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
CEL = ROOT/'docs/plany/diap/cel'
HEADER = ['n','opisanie_ili_pravilo','R_sharpe_ew','R1_sharpe_ew','R2_sharpe_ew',
          'R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):
            h.update(data)
    return h.hexdigest()


def record(strategy, description, metrics=None):
    """Append-only ledger; existing unfamiliar schemas are refused."""
    path=CEL/f'prosmotry_c101_{strategy}.csv'
    n=0
    previous=[]
    if path.exists():
        with path.open(newline='') as f:
            reader=csv.reader(f)
            if next(reader)!=HEADER:
                raise ValueError(f'Unexpected ledger schema: {path}')
            previous=list(reader)
            n=len(previous)
    m=metrics or {}
    prefix=description.split(';')[0]+';'
    if any(row[1].startswith(prefix) for row in previous):
        description+='; повтор просмотра'
    description+='; signal_source='+sha(Path(__file__).with_name('c101_signals.py'))[:12]
    values=[m.get(k,'') for k in ('sharpe_ew','R1','R2','dohodnost_pct',
        'prosadka_pct','dolya_pribylnyh_dnej_pct')]
    with path.open('a',newline='') as f:
        writer=csv.writer(f)
        if n==0 and path.stat().st_size==0:
            writer.writerow(HEADER)
        writer.writerow([n+1,description,*values])


def controls():
    card=json.loads((ROOT/'docs/plany/diap/kartochki/C14_varianty.json').read_text())
    op5=next(v['opisanie'] for v in card['varianty'] if v['nomer']==1401)
    with (CEL/'reestr.csv').open() as f:
        op6=json.loads(next(r['opisanie'] for r in csv.DictReader(f) if r['nomer']=='355'))
    op6['razmer']=1.
    return {'S5':op5,'S6':op6}


def central(market, name):
    poz, parts, events = {}, [], []
    for ticker,b in market['bary'].items():
        raw=signals(b,name)
        pos=execute(b,raw,name[:2])
        poz[ticker]=pos
        frame=I.v_dni(b,pos)
        frame.insert(0,'ticker',ticker)
        parts.append(frame)
        events.append(pd.DataFrame({'ticker':ticker,'vremya':b.vremya,
            'signal':raw,'poz':pos}))
    E._plecho(market,poz)
    codes={t:np.zeros(len(v),np.int8) for t,v in poz.items()}
    trades=I.sdelki_iz_pozicij(market['bary'],poz,codes)
    return {'dni':pd.concat(parts,ignore_index=True),'sdelki':trades,
        'events':pd.concat(events,ignore_index=True)}


def metrics(market, rez, strategy):
    days, trades = rez['dni'],rez['sdelki']
    m=P.pokazateli(days,market['stavka'],WINDOW,market['bumagi'])
    rp=P.ryad_portfelya(days,market['stavka'],WINDOW,market['bumagi'])
    m['years']={str(y):P.srez_goda(rp,pd.Timestamp(y,1,1),
        min(pd.Timestamp(y,12,31),WINDOW[1]))['sharpe_ew'] for y in range(2015,2022)}
    for key,window in [('R1',(WINDOW[0],pd.Timestamp('2018-12-31'))),
            ('R2',(pd.Timestamp('2019-01-01'),WINDOW[1]))]:
        m[key]=P.pokazateli(days,market['stavka'],window,market['bumagi'])['sharpe_ew']
    reduced,count=ST.bez_luchshih_sdelok(days,trades,WINDOW,.05)
    m['without_best5']=P.pokazateli(reduced,market['stavka'],WINDOW,market['bumagi'])['sharpe_ew']
    m['removed_best5']=int(count)
    m['mera']=P.mera(strategy,m)
    m['deviations']=P.otstavaniya(strategy,m)
    return m


def primary(m, control, strategy):
    rules={'sharpe>=1.5':m['sharpe_ew']>=1.5,
        'all_years>0':all(np.isfinite(v) and v>0 for v in m['years'].values()),
        'measure<=control':m['mera']<=control['mera'],
        'drawdown>=control':m['prosadka_pct']>=control['prosadka_pct'],
        'without_best5':m['without_best5']>=(.7 if strategy=='S5' else 1.)}
    return {'passed':all(rules.values()),'conditions':rules,
        'not_evaluated_yet':['correlations','neighbours','random_controls',
            'second_parts_full_admission','additional12_stocks']}


def inputs():
    paths=[D.PUTI['M10']/f'{t}.parquet' for t in D.BUMAGI]
    paths += [D.PUTI[k] for k in ('imoex','dividendy','stavka','stavka_cbr')]
    paths += [Path(__file__),Path(__file__).with_name('c101_signals.py'),
        ROOT/'docs/plany/diap/kartochki/C101.md',
        Path(__file__).with_name('c100_signals.py')]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def evaluate(market, name, strategy, callback, out):
    try:
        rez=callback()
        m=metrics(market,rez,strategy)
        for key in ('dni','sdelki','events'):
            if key in rez:
                rez[key].to_parquet(out/f'{name}_{key}.parquet',index=False)
        record(strategy,f'C101 {name}; '+('пересчёт известного' if name.startswith('control')
            else f'конфигурация; parameter={CENTRES[name]}'),m)
        return m
    except Exception as error:
        record(strategy,f'C101 {name}; ошибочный прогон: {type(error).__name__}: {error}')
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--controls-only',action='store_true')
    args=parser.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    hashes=inputs()
    market=D.zagruzit('razrabotka','M10',kesh=False)
    latest=max(b.vremya.max() for b in market['bary'].values())
    assert latest<=pd.Timestamp('2021-12-30 23:59:59')
    result={'window':[str(d.date()) for d in WINDOW],'last_bar':str(latest),
        'input_sha256':hashes,'controls':{},'centres':{},'parameters':DESCRIPTIONS}
    for strategy,op in controls().items():
        result['controls'][strategy]=evaluate(market,f'control_{strategy}',strategy,
            lambda op=op:E.poschitat(market,op),out)
    if not args.controls_only:
        for name in NAMES:
            m=evaluate(market,name,name[:2],lambda name=name:central(market,name),out)
            m['primary_screen']=primary(m,result['controls'][name[:2]],name[:2])
            result['centres'][name]=m
            print(name,m['sharpe_ew'],m['primary_screen'],flush=True)
    assert inputs()==hashes,'Input files changed during calculation'
    result['output_sha256']={p.name:sha(p) for p in out.glob('*.parquet')}
    (out/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,default=float))
    print(out/'result.json',flush=True)


if __name__=='__main__':
    main()
