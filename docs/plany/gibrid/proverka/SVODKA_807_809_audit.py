"""Document and signed early aggregate audit. No panels, model code or R22."""
import csv
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path
R = Path(__file__).resolve().parents[1]
used = set()
def text(n):
    assert 'r22' not in n.lower()
    p = R/n
    used.add(p)
    return p.read_text()
def rows(n):
    return list(csv.DictReader(text(n).splitlines()))
def one(rr, **keys):
    out = [x for x in rr if all(x[k] == str(v) for k,v in keys.items())]
    assert len(out) == 1, (keys,len(out))
    return out[0]
def rnd(x,s):
    assert f'{x:.{len(s.split(".")[-1])}f}' == s, (str(x),s)
report = text('OTCHET_krugi_807_809.md')
previous = text('OTCHET_krugi_804_806.md')
assert report.split('```')[1] == previous.split('```')[1]
detail={n:rows(f'proverka/detail{n}.csv') for n in (807,808)}
blocks={n:rows(f'proverka/blocks{n}.csv') for n in (807,808)}
for n in (807,808):
    assert len(detail[n])==306 and len(blocks[n])==18
    gates=rows(f'proverka/gate{n}.csv')
    assert len(gates)==6 and sum(int(x['passed']) for x in gates)==(0 if n==807 else 6)
assert all(all(int(x[c])<17 for c in ('A','R','S')) for x in blocks[807] if 'Q' in x['block'])
assert all(all(int(x[c])==17 for c in ('A','R','S')) for x in blocks[808])
for year,extra,z in [('2016',750,'0.762313'),('2018',364,'0.775092')]:
    a=[x for x in detail[807] if x['block']==year]
    b=[x for x in detail[808] if x['block']==year]
    assert sum(int(x['live']) for x in b)-sum(int(x['live']) for x in a)==extra
    rnd(sum(D(x['Z']) for x in b)/sum(D(x['live']) for x in b),z)
assert one(detail[807],block=2016,ticker='LSRG')['live']=='13'
ledger=rows('proverka/ledger809.csv')
assert len(ledger)==1782
expected=[('2016',1,'R','0.261932'),('2016',5,'A','0.288262'),
 ('2016',22,'S','0.313629'),('2018',1,'A','0.376549'),
 ('2018',5,'A','0.416489'),('2018',22,'S','0.425997')]
minima=[]
for year,h,rule,value in expected:
    c={x['rule']:x for x in ledger if x['block']==year and x['h']==str(h)}
    best=min(('A_J','R_J','S_J'),key=lambda k:D(c[k]['loss']))
    assert best==rule+'_J'
    rnd(D(c[best]['loss']),value)
    assert value.replace('.',',') in report
    for k in ('XP','O_J'):
        assert f"{D(c[k]['loss']):.6f}".replace('.',',') in report
    minima.append(dict(year=year,h=h,rule=best,loss=c[best]['loss']))
def loss(year,rule):
    return D(one(ledger,block=year,h=22,rule=rule)['loss'])
rnd(loss('2016','O_J')-loss('2016','A_J'),'0.000097')
rnd(loss('2018','A_J')-loss('2018','O_J'),'0.000736')
rnd(loss('2018','A_J')-loss('2018','XP'),'0.000114')
for year,v in [('2016','0.00000141'),('2018','0.00003908')]:
    rnd(loss(year,'A_J')-loss(year,'S_J'),v)
assert loss('2016','R_J')>loss('2016','A_J')
assert loss('2018','R_J')<loss('2018','A_J')
assert loss('2018','A_Dg')>loss('2018','O_Dg')
a=one(ledger,block=2018,h=22,rule='A_J');xp=one(ledger,block=2018,h=22,rule='XP')
rnd(100*(1-D(a['rmse'])/D(xp['rmse'])),'0.004')
rnd(100*(1-D(a['mae'])/D(xp['mae'])),'0.072')
days=rows('proverka/days809.csv')
assert len(days)==4554
r=one(days,block=2018,h=22,rule='S_J',date='2018-03-07')
rnd(D(r['own']),'0.00001963')
e=one(rows('proverka/effects809.csv'),block=2018,h=22,rule='A_J')
linear=D(e['signal'])+D(e['offset'])
rnd(linear,'0.000721')
assert D(e['cost'])>linear>0
# Convexity: along u=t*b, gain(t)<=t*gain'(0)<=max(0,gain'(0)), 0<=t<=1.
# This bound is relative to XP; no assertion for the distinct O parent.
dec=rows('proverka/decision809.csv')
assert len(dec)==18 and sum(int(x['passed']) for x in dec)==0
assert max(int(x['wins']) for x in dec)==1 and max(int(x['names']) for x in dec)==3
assert 213476+1782==215258 and 1782*3==5346
for tok in ('1782','5346','215258','24147','2099','2038','6317','6135','2102','2048','6326','6198'):
    assert tok in report
for tok in ('24147','2099','2038','6317','6135','2102','2048','6326','6198'):
    assert tok in previous
for n in (807,808,809):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
assert '2 541 330' in text('proverka/VERDIKT_809.md')
assert '13 passed' in text('deep_809/RECHECK.txt')
m=rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [x['rounds'] for x in m]==['807','808','809']
assert [x['result'] for x in m]==['0 из 6','6 из 6','0 из 18']
mp=text('g006/knowledge/MAP.md').split('## 807–809.')[1]
for token in ('S01','S02','S91','S92','К810','К811','К812','пропуска'):
    assert token in mp
links=re.findall(r'\]\(([^)]+)\)',report)
local=[x for x in links if not x.startswith('https://')]
assert all((R/x).is_file() for x in local)
assert len(links)-len(local)==1
assert 'https://public.econ.duke.edu/~boller/Papers/BMPQ.pdf#page=6' in links
for n in ('g006/knowledge/LITERATURE810_CHECK.md','g006/sources/S91_CHECK.md','g006/sources/S92_CHECK.md'):
    text(n)
card=text('kartochki/K812_krug809.md')
assert 'O, ровно 15 колонок' in card and 'S=O+A+S' in card
widths=[max(map(len,x.splitlines()),default=0) for x in report.split('```')[1::2]]
assert max(widths)<=60
out=dict(status='PASS_IN_SCOPE',excluded='R22, panels, new estimates, external requests',
 minima=minima,links=len(links),widths=widths,early=1782,values=5346,cumulative=215258,
 sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(used)})
Path(__file__).with_name('SVODKA_807_809_CHECK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print('PASS: support; six minima; effects; counts; map; references; theory. No R22.')
