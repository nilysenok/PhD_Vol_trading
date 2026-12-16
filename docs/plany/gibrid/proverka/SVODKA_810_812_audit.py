"""Only closed documents and signed independent aggregates. No R22 or panels."""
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
    found=[x for x in rr if all(x[k]==str(v) for k,v in keys.items())]
    assert len(found)==1,(keys,len(found))
    return found[0]
def rnd(x,s):
    assert f'{x:.{len(s.split(".")[-1])}f}'==s,(str(x),s)
report=text('OTCHET_krugi_810_812.md')
previous=text('OTCHET_krugi_807_809.md')
assert report.split('```')[1]==previous.split('```')[1]
ray=rows('proverka/ray810.csv');joint=rows('proverka/joint810.csv');personal=rows('proverka/personal810.csv')
assert (len(ray),len(joint),len(personal))==(36,36,612)
assert sum(D(x['d0'])>D('1e-12') and D(x['d1'])<D('-1e-12') for x in ray)==10
assert sum(D(x['d0'])>D('1e-12') and D(x['dv'])<D('-1e-12') for x in ray)==6
for rule,gain,best in [('A_J','-0.000114','0.000156'),('R_J','-0.000113','0.000157'),('S_J','-0.000075','0.000173')]:
    r=one(ray,block=2018,h=22,rule=rule,base='xp')
    rnd(D(r['gain']),gain);rnd(D(r['best']),best)
    for value in (gain,best):
        assert value.replace('-', '\u2212').replace('.',',') in report
    assert D(one(ray,block=2018,h=5,rule=rule,base='xp')['dv'])<0
    assert D(r['dv'])>0
for year in ('2016','2018'):
    for family,count in [('H',3),('V',3 if year=='2016' else 0),('I',0)]:
        a=[x for x in joint if (x['block'],x['base'],x['family'])==(year,'xp',family)]
        assert len(a)==3 and sum(x['sign']=='1' for x in a)==count
assert all(x['sign']!='1' for x in joint if x['base']=='own')
assert D(one(ray,block=2018,h=22,rule='A_J',base='own')['d0'])<0
assert D(one(ray,block=2018,h=22,rule='S_J',base='own')['d1'])>0
assert 36*7+612*3+36*4==2232
for n in (811,812):
    rr=rows(f'proverka/detail{n}.csv');bb=rows(f'proverka/blocks{n}.csv');gg=rows(f'proverka/gate{n}.csv')
    assert (len(rr),len(bb),len(gg))==(918,18,6)
    if n==811:
        expectations={'O':(0,0),'S':(4,12),'T':(1,7)}
        for channel,(short,long) in expectations.items():
            for branch,wins in [('full',short),('T2019',long)]:
                g=one(gg,branch=branch,channel=channel)
                assert int(g['wins'])==wins
                assert int(g['passed'])==int(channel=='S')
        assert all(int(x['O'])<17 for x in bb if 'Q' in x['block'])
    else:
        assert all(x['passed']=='0' and x['outer']=='1' for x in gg)
        for x in gg:
            assert int(x['wins'])==(1 if x['branch']=='T2019' and x['channel'] in ('A','L') else 0)
        assert all(int(x[k])==17 for x in bb if x['block'] in ('2016','2018') for k in ('A','L','C'))
        failing=set();counts={}
        for channel in ('A','L','C'):
            bad=[]
            for x in rr:
                ok=(int(x['live'])>=22 and int(x[channel+'nz'])>=22 and int(x[channel+'free'])>=2 and int(x[channel+'plus'])>=1 and int(x[channel+'minus'])>=1)
                if not ok: bad.append(x);failing.add(x['ticker'])
            counts[channel]=len(bad)
        assert counts=={'A':59,'L':62,'C':69}
        assert failing=={'PHOR','LSRG'}
mechanisms=rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [x['rounds'] for x in mechanisms]==['810','811','812']
assert [x['result'] for x in mechanisms]==['к XP H 6 из 6 V 3 из 6 I 0 из 6','только S проходит обе ветви','0 из 6']
mp=text('g006/knowledge/MAP.md').split('## 810–812.')[1]
for token in ('S01','S02','S93','К814','К815','Активность влияет на измеримость'):
    assert token in mp
for n in (810,811,812):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
for n in ('kartochki/K813_krug810.md','kartochki/K814_krug811.md','kartochki/K815_krug812.md','g006/sources/S93_CHECK.md','g006/knowledge/RESERVE812_PRE.md','g006/knowledge/RESERVE812_CHECK.md','review_810/CHECK.md'):
    text(n)
for tok in ('215258','24147','2099','2038','6317','6135','2102','2048','6326','6198'):
    assert tok in report and tok in previous
assert '2232' in report and '36 знаков' in report
rnd(D(str(.05*(.2-math.log1p(.2)))),'0.000884')
rnd(D(str(.05*(1/1.2+math.log1p(.2)-1))),'0.000783')
links=re.findall(r'\]\(([^)]+)\)',report)
assert all(not x.startswith('http') and (R/x).is_file() for x in links)
widths=[max(map(len,x.splitlines()),default=0) for x in report.split('```')[1::2]]
assert max(widths)<=60
out=dict(status='PASS_IN_SCOPE',excluded='R22, panels, implementations, new estimates',
 links=len(links),widths=widths,interior=10,date_sensitive=6,diagnostic_numbers=2232,signs=36,
 early_added=0,cumulative=215258,sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(used)})
Path(__file__).with_name('SVODKA_810_812_CHECK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print('PASS: rays, joint constraints, support, counts, registry, map, references, scenario. R22 excluded.')
