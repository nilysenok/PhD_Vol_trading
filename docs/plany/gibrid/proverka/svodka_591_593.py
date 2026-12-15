"""Audit the published summary only. Run in docs/plany/gibrid with python3 -B."""
import csv
import gzip
import hashlib
import io
import math
import re
import subprocess
from pathlib import Path
from itertools import product

assert Path.cwd().parents[2].name == 'PhD_Vol_trading_gl3v_gibrid'
assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
def read(p):
    data=Path(p).read_bytes()
    print(hashlib.sha256(data).hexdigest(),p)
    return (gzip.decompress(data) if p.endswith('.gz') else data).decode('utf-8-sig')
def csvs(p): return list(csv.DictReader(io.StringIO(read(p))))
def unique(rows,keys):
    q={tuple(r[s] for s in keys.split()):r for r in rows}
    assert len(q)==len(rows)
    return q
def norm(x):return ' '.join(x.split())
def ru(x):return x.replace('.',',').replace('-','−')
def fmt(x):return ru(f'{x:.6f}')
s=read('OTCHET_krugi_591_593.md')
prev=read('SVODKA_588_590.md')
old=read('OTCHET_krugi_150_152.md')
blocks=s.split('```')[1::2]
assert s.count('```')==6
print('column widths', [max(map(len,b.splitlines())) for b in blocks])
assert all(len(l)<=60 and '\t' not in l for b in blocks for l in b.splitlines())
assert 'H152_P22 6/6 3/6 + + − −' in norm(old)
horizons=('1','5','22')
targets=(.292,.469,.678,.207,.293,.310)
summary=unique(csvs('g006/significance/r152/summary.csv'),'period h')
lines=[norm(l) for l in blocks[0].splitlines()]
prev_lines=[norm(l) for l in prev.splitlines()]
base=[l.split() for l in old.split('### H152_P22')[1].split('```')[1].splitlines() if re.match('^20|^03',l)]
assert len(base)==9
for r,g in zip(base[:6],targets):
    p,h,goal,v,d,flag=r
    assert float(goal)==g
    text=ru(f'{"full" if p=="2017–25" else "2019"} {h} {g:.3f} {v} {float(v)-g:+.6f} '+('да' if float(v)<=g else 'выше'))
    assert text in lines and text in prev_lines
assert 'По 03.02.2026 '+' '.join(ru(r[3]) for r in base[6:]) in lines
assert all(l in prev_lines for l in lines if l.startswith(('По 03.02','Без 2022')))
for h in horizons:
    r=summary['full',h]
    assert r['rule']=='H152_P22'
    values=[float(r[k]) for k in ('p2','holm3','holm9')]+[float(summary['full_bez2022',h]['p2'])]
    text=h+' '+' '.join(ru(f'{v:.5f}' if v>=1e-5 else f'{v:.2e}') for v in values)
    assert text in lines and text in prev_lines
    assert (values[0]<.01)==(h=='1')
for title,k,nd in [('HLN','p2_hln',5),('Блоки','p_boot',4)]:
    assert title+' '+' '.join(ru(f'{float(summary["full",h][k]):.{nd}f}') for h in horizons) in lines
led={}
dec={}
keys='branch block h rule'
for n,count in [(591,1350),(592,594),(593,486)]:
    led[n]=rows=unique(csvs(f'early_{n}/ledger.csv'),keys)
    dec[n]=unique(csvs(f'early_{n}/decision.csv'),'branch h signal')
    assert len(rows)==count and len(dec[n])==18
    blocks0={(p,str(y)) for p,y in [('full',2016),('T2019',2018)]}
    blocks0|={(p,f'{y}Q{j}') for p,stop in [('full',2016),('T2019',2018)] for y in range(2015,stop) for j in range(1,5)}
    names={k[3] for k in rows}
    assert set(rows)=={(*b,h,k) for b in blocks0 for h,k in product(horizons,names)}
    for (p,b,h,k),row in rows.items():
        ref=led[591][p,b,h,'B']
        for field in ('n','zeros','days'):assert row[field]==ref[field]
        if k=='B':assert math.isclose(float(row['loss']),float(ref['loss']),abs_tol=1e-14,rel_tol=0)
    assert sum(17*int(r['days']) for r in rows.values())=={591:1925250,592:847110,593:693090}[n]
    if n!=592:assert all(r['passed']=='False' for r in dec[n].values())
checked=unique(csvs('proverka/FORECAST_COMPARE_591.csv'),keys)
assert led[591].keys()==checked.keys() and sum(int(v['n']) for v in checked.values())==1925250
assert all(checked[k]['primary_sha']==r['sha256'] for k,r in led[591].items())
years=[('full','2016'),('T2019','2018')]
lines=[norm(l) for l in blocks[1].splitlines()]
for n,rule,desc in [(591,'B','B'),(591,'PCV','591 концентрация PCV'),(592,'XP','592 два состояния XP'),(593,'L1','593 удержание L1'),(593,'L2','593 баланс L2'),(593,'L3','593 время L3')]:
    assert desc+' '+' '.join(fmt(float(led[n][p,y,'22',rule]['loss'])) for p,y in years) in lines
effect=unique(csvs('early_593/effect.csv'),keys)
for (p,y),w,rows in zip(years,[1,5],[2988,3249]):
    def loss(n,r,h='22',fld='loss'):return float(led[n][p,y,h,r][fld])
    assert loss(591,'PCV')<loss(591,'POV')
    if y=='2018':assert loss(591,'MCV')<loss(591,'PCV')
    assert loss(592,'XP')<min(loss(592,k) for k in ['B','LP','ZP'])
    assert int(dec[592][p,'22','L']['wins'])==w
    for h in ('1','5'):assert dec[592][p,h,'L']['passed']=='True'
    for h in horizons:
        if y=='2016':assert loss(592,'XP',h,'mae')>loss(592,'B',h,'mae')
        else:assert loss(592,'XP',h)>loss(592,'XI',h)
    for k,parent in [('L1','R'),('L2','R'),('L3','T')]:
        dq=loss(593,k)-loss(593,parent)
        assert dq>0 and abs(float(effect[p,y,'22',k]['dq'])-dq)<1e-14
    assert int(effect[p,y,'22','L2']['use'])==rows
rep=unique(csvs('early_593_replay/ledger.csv'),keys)
assert len(rep)==27 and all(k[:2]==('full','2015Q1') and led[593][k]==r for k,r in rep.items())
path='g006/reserve/r15a/out/'
r15=csvs(path+'R15A_EARLY_LEDGER.csv.gz')
assert sum(int(r['attempts']) for r in r15)==234
assert all(r['full_openings']==r['test2019_openings']=='0' for r in r15)
assert [r['status'] for r in csvs(path+'verdict.csv.gz') if r['branch']=='ALL']==['fail']*3
assert '234 ранних R15A' in norm(prev)
for word in ['40770','24147','2102/2048','6326/6198']:assert word in blocks[2] and word in prev
total=40770+sum(map(len,led.values()))+len(rep)
assert total==43227 and 'Всего с повторами 43227' in norm(blocks[2])
for label in ['591 1350','592 594','593 и технический повтор 486+27','Новые открытия в серии 0/0']:assert label in norm(blocks[2])
for n,phrases in [(590,['752043','LKOH','неактивного']),(592,['847110','594'])]:
    v=read(f'proverka/VERDIKT_{n}.md')
    assert all(t in v for t in phrases)
assert round(.2*(.3-math.log1p(.3)),4)==.0075
print('PASS summary checks only',total)
