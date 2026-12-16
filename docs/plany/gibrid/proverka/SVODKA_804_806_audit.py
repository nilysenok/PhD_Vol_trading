"""Audit only signed early aggregates and documents; no panels or R22."""
import csv
import hashlib
import json
import math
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
    found = [r for r in rr if all(r[k] == str(v) for k,v in keys.items())]
    assert len(found) == 1, (keys,len(found))
    return found[0]
def rounded(x,s):
    assert f'{x:.{len(s.split(".")[-1])}f}' == s, (x,s)
report = text('OTCHET_krugi_804_806.md')
previous = text('OTCHET_krugi_801_803.md')
assert report.split('```')[1] == previous.split('```')[1]
ll = {n: rows(f'proverka/ledger{n}.csv') for n in (805,806)}
assert len(ll[805]) == 2214 and len(ll[806]) == 2862
minima = []
expected = [('2016',1,'H','0.258597','A','0.259201'),
 ('2016',5,'H','0.285443','A','0.286021'),
 ('2016',22,'H','0.304978','A','0.306172'),
 ('2018',1,'U','0.379786','C','0.378751'),
 ('2018',5,'U','0.416619','A','0.416375'),
 ('2018',22,'H','0.428036','U','0.426654')]
for year,h,r5,v5,r6,v6 in expected:
    branch = 'full' if year == '2016' else 'T2019'
    for n, names,rule,val in [(805,'HLU',r5,v5),(806,'AUC',r6,v6)]:
        c={r['rule']:r for r in ll[n] if (r['branch'],r['block'],r['h'])==(branch,year,str(h))}
        win=min(names,key=lambda k:D(c[k+'R_X']['loss']))
        assert win==rule
        rounded(D(c[win+'R_X']['loss']),val)
        assert val.replace('.',',') in report
        minima.append(dict(n=n,year=year,h=h,rule=win,value=c[win+'R_X']['loss']))
    assert one(ll[805],branch=branch,block=year,h=h,rule='XP')['loss']==one(ll[806],branch=branch,block=year,h=h,rule='XP')['loss']
def loss(n,year,rule,h=22):
    return D(one(ll[n],block=year,h=h,rule=rule)['loss'])
rounded(loss(805,'2016','XP')-loss(805,'2016','HR_X'),'0.009195')
rounded(loss(805,'2016','OR_X')-loss(805,'2016','HR_X'),'0.000114')
rounded(loss(805,'2016','VR_X')-loss(805,'2016','HR_X'),'0.000045')
rounded(loss(805,'2018','HR_X')-loss(805,'2018','XP'),'0.002113')
rounded(loss(806,'2018','IR_X')-loss(806,'2018','UR_X'),'0.001349')
rounded(loss(806,'2018','UR_X')-loss(806,'2018','XP'),'0.000732')
rounded(loss(806,'2016','UR_X')-loss(806,'2016','IR_X'),'0.002638')
u=one(ll[806],block=2018,h=22,rule='UR_X'); xp=one(ll[806],block=2018,h=22,rule='XP')
rounded(100*(D(u['rmse'])/D(xp['rmse'])-1),'0.016')
rounded(100*(D(xp['mae'])-D(u['mae']))/D(xp['mae']),'0.243')
for year in ('2016','2018'):
    for control in ('WR_X','TR_X'):
        assert (loss(806,year,'CR_X')<loss(806,year,control)) == (year=='2016')
    # Alignment has no common beneficial sign across years on either side.
assert not all(loss(806,y,'AR_X')<loss(806,y,'LR_X') for y in ('2016','2018'))
assert not all(loss(806,y,'UR_X')<loss(806,y,'VR_X') for y in ('2016','2018'))
for n in (805,806):
    dec=rows(f'proverka/decision{n}.csv')
    assert len(dec)==18 and sum(int(r['passed']) for r in dec)==0
assert one(rows('proverka/decision805.csv'),branch='full',h=22,rule='H')['names']=='0'
g=rows('proverka/groups805.csv')
gg = {r['rule']: {x['key']: D(x['dq']) for x in g if (x['block'],x['h'],x['rule'],x['axis'])==('2016','22',r['rule'],'ticker')} for r in g if r['rule'] in ('HR_X','XP')}
assert sum(gg['HR_X'][k]<gg['XP'][k] for k in gg['XP'])==14
days=rows('proverka/days806.csv')
assert len(days)==4554
worst=min((r for r in days if (r['block'],r['h'],r['rule'])==('2018','22','UR')),key=lambda r:D(r['xp']))
assert worst['date']=='2018-03-07'
rounded(D(worst['xp']),'-0.001228')
p=one(rows('proverka/personal804.csv'),branch='full',block=2016,h=22,source='G',ticker='PHOR')
rounded(100*D(p['max_p']),'52.8')
dec=rows('proverka/decision804.csv')
assert all(r['passed']=='1' for r in dec if r['rule'] in ('JG','JB','JU'))
ss=[r for r in dec if r['rule']=='S' and r['passed']=='1']
assert len(ss)==3 and {r['branch'] for r in ss}=={'T2019'}
assert 2754+7344+54+30==10182
assert 2214+2862==5076 and 5076*3==15228 and 208400+5076==213476
for tok in ('5076','15228','213476','24147','2099','2038','6317','6135','2102','2048','6326','6198'):
    assert tok in report
for tok in ('24147','2099','2038','6317','6135','2102','2048','6326','6198'):
    assert tok in previous
for n in (804,805,806):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
assert '3 157 410' in text('proverka/VERDIKT_805.md')
assert '4 081 530' in text('proverka/VERDIKT_806.md')
assert '20 passed' in text('deep_806/RECHECK.txt')
m=rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [r['rounds'] for r in m]==['804','805','806']
assert [r['result'] for r in m]==['три опоры проходят поддержку','0 из 18','0 из 18']
mp=text('g006/knowledge/MAP.md').split('## 804–806.')[1]
for token in ('S01','К621','S90','К808 и К809 не прошли','К807','даты выдачи'):
    assert token in mp
links=re.findall(r'\]\(([^)]+)\)',report)
assert all((R/p).is_file() for p in links)
widths=[max(map(len,s.splitlines()),default=0) for s in report.split('```')[1::2]]
assert max(widths)<=60
for n in ('S90','S73'):
    text(f'g006/sources/{n}_CHECK.md')
# Theory scenario only: 10% conditional uplift known and exactly compensated.
rounded(D(str(.1*(.1-math.log1p(.1)))),'0.000469')
rounded(D(str(.1*(math.log1p(.1)+1/1.1-1))),'0.000440')
result=dict(status='PASS_IN_SCOPE',excluded='R22, panels, new estimates',minima=minima,
 links=len(links),widths=widths,early=5076,values=15228,cumulative=213476,
 sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(used)})
Path(__file__).with_name('SVODKA_804_806_CHECK.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('PASS: 12 minima; scalar claims; controls; all decisions; counts; map; references; theory. R22 excluded.')
