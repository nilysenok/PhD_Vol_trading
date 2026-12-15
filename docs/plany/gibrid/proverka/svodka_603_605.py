"""Independent audit from published aggregates only, no primary forecasts."""
from pathlib import Path
import math,re,subprocess
import pandas as pd
R=Path(__file__).resolve().parents[1]
assert subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip()=='gl3-v-gibrid'
t=(R/'OTCHET_krugi_603_605.md').read_text();previous=(R/'OTCHET_krugi_600_602.md').read_text()
def read(p):return pd.read_csv(R/p,float_precision='round_trip',dtype={'block':str})
L={n:read(f'early_{n}/ledger.csv') for n in (603,604,605)}
def q(n,b,h,r):
 d=L[n];z=d[(d.branch==b)&(d.block==('2016' if b=='full' else '2018'))&(d.h==h)&(d.rule==r)]
 assert len(z)==1;return float(z.loss.iloc[0])
for n,rows,size in [(603,756,1078140),(604,1242,1771230),(605,918,1309170)]:
 assert len(L[n])==rows and len(L[n].drop_duplicates(['branch','block','h','rule']))==rows
 assert int((L[n].days*17).sum())==size
 d=read(f'early_{n}/decision.csv');assert len(d)==18 and not d.passed.any()
 assert str(rows) in t
 print('COUNTS',n,rows,size,'0/18')
assert sum(len(x) for x in L.values())==2916 and sum(int((x.days*17).sum()) for x in L.values())==4158540
assert 51016+756+1242+918==53932
for v in ('51016','53932','24147','2102/2048','6326/6198','0/0','4158540','2916'):assert v in t
for v in ('51016','24147','2102/2048','6326/6198','0/0'):assert v in previous
assert '53932' in (R/'ZHURNAL.md').read_text()
print('COUNTERS 2916 attempts; cumulative53932; base totals preserved;0/0 new openings')
items=[(603,'XP','XP'),(603,'603 частота P','P'),(603,'603 избыток U','U'),(603,'603 дефицит D','D'),(604,'604 обе S','SR'),(604,'604 одна G','GR'),(604,'604 ни одна I','IR'),(605,'605 середина F','FA'),(605,'605 удержание R','RA'),(605,'605 поздний L','LA')]
for n,label,r in items:
 line=next(x for x in t.splitlines() if x.strip().startswith(label+' ') and re.search(r'\d+,\d+',x))
 assert re.findall(r'\d+,\d+',line)==[f'{q(n,b,22,r):.6f}'.replace('.',',') for b in ('full','T2019')]
mech=[(n,r) for n,_,r in items if r!='XP']
assert min(mech,key=lambda x:q(x[0],'full',22,x[1]))==(605,'RA')
assert min(mech,key=lambda x:q(x[0],'T2019',22,x[1]))==(605,'LA')
print('TABLE20 cells and both restricted minima PASS')
for b in ('full','T2019'):
 for h in (1,5,22):
  for r in ('P','U'):assert q(603,b,h,r)>q(603,b,h,'XP')
  assert q(604,b,h,'SR')<q(604,b,h,'SH')
 assert q(604,b,22,'SR')>q(604,b,22,'XP')
 for r in ('R','L'):
  assert q(605,b,22,r+'A')<q(605,b,22,'XP') and q(605,b,22,r+'A')<q(605,b,22,r+'T')
 assert q(605,b,22,'LE')<q(605,b,22,'LA')
 assert q(605,b,5,'RA')>q(605,b,5,'XP')
tr=read('early_603/transfer.csv')
z=tr[(tr.h==22)&tr.block.isin(['2016','2018'])]
assert len(z)==2 and z[z.branch=='full'].outD.iloc[0]>0>z[z.branch=='T2019'].outD.iloc[0]
g=read('early_605/groups.csv');z=g[(g.branch=='T2019')&(g.h==22)&(g.axis=='ticker')&(g.rule=='RA')].set_index('key').dq
base=g[(g.branch=='T2019')&(g.h==22)&(g.axis=='ticker')&(g.rule=='XP')].set_index('key').dq
assert len(z)==len(base)==17
assert abs((z-base).sum()-(q(605,'T2019',22,'RA')-q(605,'T2019',22,'XP')))<1e-13
assert -(z-base).min()>q(605,'T2019',22,'XP')-q(605,'T2019',22,'RA')
g=read('early_605/gains.csv');z=g[(g.branch=='T2019')&(g.block=='2018')&(g.h==22)&(g.signal=='LA')].iloc[0]
assert 0<z.gain<z.best_s
print('CLAIMS six P/U,Sdepth comparisons,D increment sign,R/L and concentration PASS')
start='## Опора сравнения\n';end='## Исследовательские варианты';oldend='## Диагностика профиля'
assert t.split(start,1)[1].split(end,1)[0]==previous.split(start,1)[1].split(oldend,1)[0]
print('H152 previous already-verified block byte-identical; no old estimates recalculated')
inside=False;width=[];over=[]
for n,line in enumerate(t.splitlines(),1):
 if line.startswith('```'):inside=not inside;continue
 if inside:width.append(len(line))
 if len(line)>60:over.append((n,len(line)))
assert max(width)<=60 and not over
print('WIDTH max tables',max(width),'alllines<=60')
x=.5*(.05-math.log(1.05));assert f'{x:.6f}'=='0.000605'
print('SCENARIO',x,'=0.000605 formatted')
log=(R/'deep_605/TEST591_605.txt').read_text();assert re.search(r'\b102 passed in ',log)
for n in (603,604,605):assert 'PASS' in (R/f'proverka/VERDIKT_{n}.md').read_text()
print('102author tests documented by saved repeat; individual numerical verdicts PASS')
print('PASS published-aggregate-only audit; source forecast/input reads0')
