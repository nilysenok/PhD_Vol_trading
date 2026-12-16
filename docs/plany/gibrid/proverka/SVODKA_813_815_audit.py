"""Audit of signed early aggregates and closed documents only."""
import csv
import hashlib
import json
import math
import re
from decimal import Decimal as D
from pathlib import Path
R=Path(__file__).resolve().parents[1]
used=set()
def text(n):
    assert 'r22' not in n.lower()
    p=R/n;used.add(p)
    return p.read_text()
def rows(n):
    return list(csv.DictReader(text(n).splitlines()))
def one(rr,**keys):
    a=[x for x in rr if all(x[k]==str(v) for k,v in keys.items())]
    assert len(a)==1,(keys,len(a))
    return a[0]
def total(rr,key,**keys):
    return sum(int(x[key]) for x in rr if all(x[k]==str(v) for k,v in keys.items()))
def rnd(x,s):
    assert f'{x:.{len(s.split(".")[-1])}f}'==s,(str(x),s)
report=text('OTCHET_krugi_813_815.md');previous=text('OTCHET_krugi_810_812.md')
assert report.split('```')[1]==previous.split('```')[1]
d={n:rows(f'proverka/detail{n}.csv') for n in (813,814,815)}
assert [len(d[n]) for n in d]==[306,306,918]
for n in (813,814,815):
    b=rows(f'proverka/blocks{n}.csv');g=rows(f'proverka/gate{n}.csv')
    assert len(b)==(54 if n==815 else 18)
    assert len(g)==(18 if n==815 else 6)
    assert all(int(x['passed'])==int(n==815) for x in g)
    if n==815:
        for x in g:
            assert int(x['wins'])==({'full':3,'T2019':11}[x['branch']] if x['channel']=='P' else {'full':4,'T2019':12}[x['branch']])
for year,old,new,incr,negative,stable,gd in [('2016',3562,3923,361,239,1,470),('2018',4030,4260,230,304,12,421)]:
    assert total(d[813],'live',block=year)==old
    assert total(d[814],'old',block=year)==old
    assert total(d[814],'live',block=year)==new and new-old==incr
    assert total(d[814],'Xminus',block=year)==negative
    assert total(d[814],'XstableM',block=year)==stable
    assert total(d[814],'GD',block=year)==gd
assert one(d[813],block=2016,ticker='PHOR')['live']=='0'
assert one(d[814],block=2016,ticker='PHOR')['live']=='144'
s=one(d[813],block=2018,ticker='SBER')
assert (s['days'],s['live'],s['Ffree'],s['Tfree'],s['Tminus'])==('254','254','254','2','2')
for year,days,uf,pf,mf in [('2016',4284,1921,2456,1300),('2018',4318,1952,2481,1224)]:
    assert total(d[815],'common',block=year,h=22)==days
    for col,val in [('Uflip',uf),('Pflip',pf),('Mflip',mf)]:
        assert total(d[815],col,block=year,h=22)==val
    for h in (1,5,22):
        rr=[x for x in d[815] if (x['block'],x['h'])==(year,str(h))]
        assert len(rr)==17
        assert all(int(x['donors'])==16*int(x['common']) for x in rr)
        assert all(int(x['common'])==int(x['days']) for x in rr)
        assert sum(int(x['Pflip']) for x in rr)>sum(int(x['Mflip']) for x in rr)
unreachable=[x for x in d[815] if x['block']=='2018' and x['h']=='22' and int(x['common'])>int(x['reachable'])]
assert len(unreachable)==1 and unreachable[0]['ticker']=='MTLR'
assert int(unreachable[0]['common'])-int(unreachable[0]['reachable'])==27
for n in (813,814,815):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
for n in ('kartochki/K816_krug813.md','kartochki/K817_krug814.md','kartochki/K818_krug815.md',
          'g006/knowledge/BRIDGE815_CHECK.md','g006/sources/S94_CHECK.md'):
    text(n)
for tok in ('215258','24147','2099','2038','6317','6135','2102','2048','6326','6198'):
    assert tok in report and tok in previous
m=rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [x['rounds'] for x in m]==['813','814','815']
assert [x['result'] for x in m]==['0 из 6','0 из 6','18 из 18']
mp=text('g006/knowledge/MAP.md').split('## 813–815.')[1]
for tok in ('S01','S02','К621','S94','К816','К817','К818','У U и M общий член'):
    assert tok in mp
links=re.findall(r'\]\(([^)]+)\)',report)
assert all(not x.startswith('http') and (R/x).is_file() for x in links)
widths=[max(map(len,x.splitlines()),default=0) for x in report.split('```')[1::2]]
assert max(widths)<=60
rnd(D(str(.1*(.1-math.log1p(.1)))),'0.00047')
rnd(D(str(.1*(1/1.1+math.log1p(.1)-1))),'0.00044')
# Full 17-name donor identity: (sum_all d - d_i)/16-d_i = 17/16*(mean_all d-d_i).
# Algebra is exact and does not identify directed links between pairs of names.
out=dict(status='PASS_IN_SCOPE',excluded='R22, panels, implementations, new estimates',
 links=len(links),widths=widths,early_added=0,cumulative=215258,
 sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(used)})
Path(__file__).with_name('SVODKA_813_815_CHECK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print('PASS: measurement counts, reversals, gates, thresholds, accounting, registry, map, references. R22 excluded.')
