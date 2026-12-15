"""Audit606–608 from published aggregates only; never loads source panels."""
from pathlib import Path
import math,re,subprocess
import pandas as pd
R=Path(__file__).resolve().parents[1]
assert subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip()=='gl3-v-gibrid'
t=(R/'OTCHET_krugi_606_608.md').read_text();previous=(R/'OTCHET_krugi_603_605.md').read_text()
def read(p):return pd.read_csv(R/p,float_precision='round_trip',dtype={'block':str})
L={n:read(f'early_{n}/ledger.csv') for n in (606,607,608)}
def q(n,b,h,r):
 d=L[n];z=d[(d.branch==b)&(d.block==('2016' if b=='full' else '2018'))&(d.h==h)&(d.rule==r)]
 assert len(z)==1;return float(z.loss.iloc[0])
for n,rows,size in [(606,1242,1771230),(607,1404,2002260),(608,1242,1771230)]:
 assert len(L[n])==rows==len(L[n].drop_duplicates(['branch','block','h','rule']))
 assert int((L[n].days*17).sum())==size
 d=read(f'early_{n}/decision.csv');assert len(d)==18 and not d.passed.any()
 assert str(rows) in t
 print('COUNTS',n,rows,size,'0/18')
assert sum(len(x) for x in L.values())==3888
assert sum(int((x.days*17).sum()) for x in L.values())==5544720
assert 53932+1242+1404+1242==57820
for literal in ('53932','57820','24147','2102/2048','6326/6198','0/0','3888','5544720'):assert literal in t
for literal in ('53932','24147','2102/2048','6326/6198','0/0'):assert literal in previous
assert '57820' in (R/'ZHURNAL.md').read_text()
print('COUNTERS3888 attempts; cumulative57820;prior totals preserved;zero new openings')
items=[(606,'XP','XP'),(606,'606 импульс FR','FR'),(606,'606 удержание RR','RR'),(606,'606 вход LR','LR'),(607,'607 личный IR','IR'),(607,'607 с рынка MR','MR'),(607,'607 на рынок BR','BR'),(608,'608 знак DR','DR'),(608,'608 модуль AR','AR'),(608,'608 наклон TR','TR')]
for n,label,r in items:
 line=next(x for x in t.splitlines() if x.strip().startswith(label+' ') and re.search(r'\d+,\d+',x))
 assert re.findall(r'\d+,\d+',line)==[f'{q(n,b,22,r):.6f}'.replace('.',',') for b in ('full','T2019')]
mech=[(n,r) for n,_,r in items if r!='XP']
assert min(mech,key=lambda x:q(x[0],'full',22,x[1]))==(607,'IR')
assert min(mech,key=lambda x:q(x[0],'T2019',22,x[1]))==(606,'RR')
print('TABLE20 cells and both restricted minima PASS')
for b in ('full','T2019'):assert q(606,b,22,'LA')>q(606,b,22,'LN')
d=read('early_607/decision.csv')
for b in ('full','T2019'):
 z=d[(d.branch==b)&(d.h==5)&(d.signal=='I')];assert len(z)==1
 assert z.names.iloc[0]==10 and z.outer.iloc[0] and z.wins.iloc[0]==0
assert q(607,'full',22,'IR')<q(607,'full',22,'XP')
assert q(607,'T2019',22,'IR')>q(607,'T2019',22,'XP')
assert q(607,'T2019',22,'IR')>q(607,'T2019',22,'IC') and q(607,'T2019',22,'IR')>q(607,'T2019',22,'IA')
assert q(607,'T2019',22,'IA')<q(607,'T2019',22,'XP')
g=read('early_607/groups.csv')
x=g[(g.branch=='T2019')&(g.h==22)&(g.axis=='month')&(g.key=='2018-03')]
mr=float(x[x.rule=='MR'].dq.iloc[0]);xp=float(x[x.rule=='XP'].dq.iloc[0])
assert xp-mr>q(607,'T2019',22,'XP')-q(607,'T2019',22,'MR')>0
for b in ('full','T2019'):
 for h in (5,22):
  for rule in ('DR','AR','TR'):assert q(608,b,h,rule)>q(608,b,h,'XP')
assert q(608,'full',22,'DR')>q(608,'full',22,'DM')
assert q(608,'T2019',22,'DR')<q(608,'T2019',22,'DM')
print('CLAIMS LA/LN,IR10names/zeroquarters/sign,IC/IA,MRmarch,608h5/h22 andDMcontrol PASS')
a='## Опора сравнения\n';b='## Исследовательские варианты'
assert t.split(a,1)[1].split(b,1)[0]==previous.split(a,1)[1].split(b,1)[0]
print('H152 prior already-verified block byte-identical;no previous estimates recalculated')
inside=False;width=[];over=[]
for n,line in enumerate(t.splitlines(),1):
 if line.startswith('```'):inside=not inside;continue
 if inside:width.append(len(line))
 if len(line)>60:over.append((n,len(line)))
assert max(width)<=60 and not over
print('WIDTH tables max',max(width),'alllines<=60')
x=-math.log(.9975)/2;assert f'{x:.6f}'=='0.001252'
assert abs(x-(-math.log(.95)/2-math.log(1.05)/2))<1e-15
print('SCENARIO',x,'=0.001252 formatted;conditionalmeans average1')
for n in (606,607,608):assert 'PASS' in (R/f'proverka/VERDIKT_{n}.md').read_text()
print('PASS published-aggregate-only audit; source forecast/input reads0')
