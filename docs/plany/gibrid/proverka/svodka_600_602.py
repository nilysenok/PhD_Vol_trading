"""Published aggregate audit of600–602, no raw forecasts or author code."""
from pathlib import Path
import math,re,subprocess
import pandas as pd
R=Path(__file__).resolve().parents[1]
assert subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip()=='gl3-v-gibrid'
t=(R/'OTCHET_krugi_600_602.md').read_text();p=(R/'OTCHET_krugi_597_599.md').read_text()
def read(path):return pd.read_csv(R/path,float_precision='round_trip',dtype={'block':str})
L={n:read(f'early_{n}/ledger.csv') for n in (600,601,602)}
def row(n,b,h,r):
 d=L[n];z=d[(d.branch==b)&(d.block==('2016' if b=='full' else '2018'))&(d.h==h)&(d.rule==r)]
 assert len(z)==1;return z.iloc[0]
def q(n,b,h,r):return float(row(n,b,h,r).loss)
assert [len(L[n]) for n in (600,601,602)]==[972,756,1404]
assert 47884+972==48856 and 48856+756==49612 and 49612+1404==51016
for literal in ('47884','972','756','1404','51016','24147','2102/2048','6326/6198','0/0'):assert literal in t
for literal in ('47884','24147','2102/2048','6326/6198','0/0'):assert literal in p
journal=(R/'ZHURNAL.md').read_text();assert '48 856' in journal and '49 612' in journal and '51016' in journal
for n in (601,602):
 d=read(f'early_{n}/decision.csv');assert len(d)==18 and not d.passed.any()
 d=L[n];assert len(d)==len(d.drop_duplicates(['branch','block','h','rule']))
d=read('early_600/decision.csv');assert len(d)==6 and not d.passed.any()
print('COUNTERS972+756+1404=3132;47884+3132=51016;0/36 and0/6 admission')
# profile diagnostics preserved as aggregate MSE, never interpreted as RV/QLIKE.
ann=L[600][L[600].block.isin(['2016','2018'])]
center=[]
for key,d in ann.groupby(['branch','block','signal']):
 assert set(d['shift'])==set(range(-1,17));assert d[d['shift']>0].margin.min()>0
 center.append(float(d[d['shift']==-1].margin.iloc[0]))
assert len(center)==6 and sum(x>0 for x in center)==3
boot=read('early_600/boot.csv')
assert len(boot.groupby(['branch','block','signal']))==6
for _,d in boot.groupby(['branch','block','signal']):assert d.gain.quantile(.025)<0<d.gain.quantile(.975)
print('PROFILE6 annual comparisons,all16permutations andbootstrapzero-crossing PASS')
items=[(601,'XP','XP'),(601,'601 согласие R','R'),(601,'601 дрейф D','D'),(601,'601 режим S','S'),(602,'602 рынок M','MXR'),(602,'602 скачки J','JXR'),(602,'602 расхожд. W','WXR')]
for n,label,r in items:
 # First stop: prose 'XP — ...' preceded the numeric table.
 line=next(x for x in t.splitlines() if x.strip().startswith(label+' ') and re.search(r'\d+,\d+',x))
 assert re.findall(r'\d+,\d+',line)==[f'{q(n,b,22,r):.6f}'.replace('.',',') for b in ('full','T2019')]
mech=[(n,r) for n,_,r in items if r!='XP']
assert min(mech,key=lambda x:q(x[0],'full',22,x[1]))==(601,'R')
assert min(mech,key=lambda x:q(x[0],'T2019',22,x[1]))==(602,'WXR')
for h in (1,5,22):assert row(601,'full',h,'R').sha256==row(601,'full',h,'F').sha256
for b in ('full','T2019'):assert q(601,b,22,'D')>q(601,b,22,'R')
g=read('early_602/gains.csv');z=g[(g.branch=='T2019')&(g.block=='2018')&(g.h==22)&(g.signal=='WXR')].iloc[0]
assert 0<z.gain<z.best_s and f'{z.gain:.6f}'=='0.002199'
tr=read('early_602/transfer.csv');z=tr[(tr.branch=='T2019')&(tr.block=='2018')&(tr.h==22)&(tr.signal=='W')].iloc[0]
assert f'{-z.difference:.5f}'=='0.00213'
for b in ('full','T2019'):
 gb=q(602,b,22,'B')-q(602,b,22,'WBR');gx=q(602,b,22,'XP')-q(602,b,22,'WXR')
 assert gb*gx>0
 if b=='full':assert gx<0
 else:assert gx>0 and abs((gx-gb)-z.difference)<1e-14
counts=read('early_602/counts.csv')
for b,bl in [('full','2016'),('T2019','2018')]:
 c=counts[(counts.branch==b)&(counts.block==bl)&(counts.h==22)]
 for r in ('MB','JB','WB','MX','JX','WX'):assert c[c.rule==r].different.sum()>1000
print('TABLE14 cells,2minima,F=R,S/Dcontext,Wdate andtransfer assertions PASS')
a='## Опора сравнения\n';b='## Диагностика профиля';oldend='## Исследовательские варианты'
assert t.split(a,1)[1].split(b,1)[0]==p.split(a,1)[1].split(oldend,1)[0]
print('H152 previous already-verified block byte-identical; no old estimates recomputed')
inside=False;width=[];over=[]
for n,line in enumerate(t.splitlines(),1):
 if line.startswith('```'):inside=not inside;continue
 if inside:width.append(len(line))
 if len(line)>60:over.append((n,len(line)))
assert max(width)<=60 and not over
print('WIDTH max tables',max(width),'alllines<=60')
ideal=.25*(.2-math.log(1.2));false=.25*(1/1.2-1+math.log(1.2))
assert f'{ideal:.5f}'=='0.00442' and f'{false:.5f}'=='0.00391'
print('SCENARIOS ideal',ideal,'false action',false)
for n in (601,602):assert 'PASS' in (R/f'proverka/VERDIKT_{n}.md').read_text()
assert 'PASS972 own and primary frozen vectors/hashes' in (R/'proverka/COMPARE600_INITIAL.txt').read_text()
assert 'PASS600 every manuscript numeric claim' in (R/'proverka/CLAIMS600_INITIAL.txt').read_text()
print('PASS published-aggregate-only audit; source forecast/input reads0')
