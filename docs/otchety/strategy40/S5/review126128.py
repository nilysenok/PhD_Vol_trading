"""Retrospective arithmetic on six published R-only documents. No market or callback."""
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
import re

K = Path(__file__).resolve().parents[5]/'PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi'
PINS = {
    'c126_evidence.json':'804dc26705c8641229bc6b37571c838eff241b607d8a0387be93c430c5778686',
    'c126_report.md':'544b0ac1ba646743e31d80a74cfdf71c4feff9d9d11f54035e6235c02b02c1b1',
    'c126_tables.md':'a948fe110dc6a52497ae160f4d0e1b0327f7c5f407d5fca972dcbcb020df559a',
    'c128_evidence.json':'8ed5a424f9edc487fa91adc07cda83481d7082097ec60320f7efd754e5ca90c6',
    'c128_report.md':'e14a2f13565617386fc8b327ecd0a43c8265992b008de6bcffacd3b9fb2e7c8e',
    'c128_tables.md':'70d73fb50f447c2abc8bd90b689f8f8d34a9eccf4d3e76448d7597efeaaeffad'}
COLUMNS = dict(sh='sharpe_ew',year='dohodnost_pct',dd='prosadka_pct',days='dolya_pribylnyh_dnej_pct',
               w5='without_best5',measure='mera',exposure='ekspoziciya_pct')
EPS = D('2e-12')


def read(name):
    raw = (K/name).read_bytes()
    if sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(name)
    return raw.decode()


def stats(n, label):
    evidence = json.loads(read(f'c{n}_evidence.json'),parse_float=D)
    table = read(f'c{n}_tables.md').split('## '+label+'\n')[1].split('## ')[0]
    key = f'C{n}:'+label
    a,b = [evidence['metrics'][role][key]['primary'] for role in ('author','independent')]
    x,y = [evidence['turnover'][role][key]['sums'] for role in ('author','independent')]
    if not (all(abs(a[k]-b[k])<=EPS for k in COLUMNS.values()) and all(abs(x[k]-y[k])<=EPS for k in x)):
        raise ValueError('published sides disagree')
    values = {k:a[v] for k,v in COLUMNS.items()}
    for k in ('r','excess'):
        values[k] = x[k]*100
    def find(pattern):
        return D(re.search(pattern,table).group(1))
    values['k'] = find(r'остаток ([-.0-9]+)')
    values['fees'] = find(r'Комиссии ([.0-9]+)')
    values['removed'] = find(r'Снято (\d+)')
    values['overnight'] = find(r'ночные ([-.0-9]+)')
    values['buys'] = a['vhodov']
    values['min_year'] = min(a['years'].values())
    values['r1'] = sum(find(r'\n'+year+r'\s+([-0-9.]+)')
                       for year in ('2015','2016','2017','2018'))
    values['r2'] = sum(find(r'\n'+year+r'\s+([-0-9.]+)') for year in ('2019','2020','2021'))
    if abs(values['r1']+values['r2']-values['r'])>D('.0035'):
        raise ValueError('year rounding')
    if values['removed']!=a['removed_best5'] or abs(values['w5']-find(r'W5 ([-.0-9]+)'))>D('.000051'):
        raise ValueError('W5 mismatch')
    return values


def dominates(a,b,cols):
    return all(a[k]>=b[k] for k in cols) and any(a[k]>b[k] for k in cols)


def run():
    for n in (126,128):
        if 'Только R' not in read(f'c{n}_report.md'):
            raise ValueError('scope')
    for s in ('S5','S6'):
        ref, other = (stats(n,'REF118-'+s) for n in (126,128))
        if any(abs(ref[k]-other[k])>EPS for k in ref):
            raise ValueError('reference mismatch')
        pool = dict(REF=ref)
        for n in (126,128):
            count = 3 if n==126 else 2 if s=='S5' else 1
            for i in range(1,count+1):
                pool[f'{n}-{i}'] = stats(n,s+'-'+str(i))
        print(s,' '.join(ref))
        print('REF',*(f'{v:.4f}' for v in ref.values()))
        for name,row in list(pool.items())[1:]:
            print(name, *(f'{row[k]-ref[k]:+.4f}' for k in ref))
        for cols in [('sh','year','dd','days'), ('excess','k','dd','days')]:
            print(cols,{n:[m for m,x in pool.items() if dominates(x,row,cols)] for n,row in pool.items()})


if __name__=='__main__':
    run()
