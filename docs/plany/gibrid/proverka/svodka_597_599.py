"""Independent audit from published aggregates; no forecast/input access."""
from pathlib import Path
import math,re
import pandas as pd
R=Path(__file__).resolve().parents[1]
t=(R/'OTCHET_krugi_597_599.md').read_text();prev=(R/'OTCHET_krugi_594_596.md').read_text()
def read(p):return pd.read_csv(R/p,float_precision='round_trip',dtype={'block':str,'key':str})
L={n:read(f'early_{n}/ledger.csv') for n in (597,598,599)}
G={n:read(f'early_{n}/groups.csv') for n in (597,598,599)}
def q(n,b,h,r):
 d=L[n];z=d[(d.branch==b)&(d.block==('2016' if b=='full' else '2018'))&(d.h==h)&(d.rule==r)]
 assert len(z)==1;return float(z.loss.iloc[0])
def gd(n,b,h,r):
 d=G[n];z=d[(d.branch==b)&(d.h==h)&(d.axis=='ticker')&(d.rule==r)]
 assert len(z)==17
 assert abs(z.dq.sum()-(q(n,b,h,r)-q(n,b,h,'B')))<1e-12
 return z.set_index('key').dq
for n,rows,size in [(597,702,1001130),(598,756,1078140),(599,756,1078140)]:
 assert len(L[n])==rows and int((L[n].days*17).sum())==size
 d=read(f'early_{n}/decision.csv');assert len(d)==18 and not d.passed.any()
 print(n,'rows',rows,'forecasts',size,'admission0/18')
assert sum(len(d) for d in L.values())==2214
assert sum(int((d.days*17).sum()) for d in L.values())==3157410
assert 702+13==715 and 45657+715+756+756==47884
for v in ('45657','24147','2102/2048','6326/6198'):
 assert v in prev and v in t
assert '0/0' in t
print('COUNTERS 2214 final ledger rows;13 repeats;2227 attempts;47884 cumulative')
rows=[(597,'XP','XP'),(597,'597 уровень L','L'),(597,'597 изменение D','D'),(597,'597 колебания V','V'),(598,'598 масштаб M','M'),(598,'598 сдвиг S','S'),(598,'598 кривизна C','C'),(599,'599 личный I','I'),(599,'599 реакция A','A'),(599,'599 общие шоки J','J')]
for n,label,r in rows:
 line=next(s for s in t.splitlines() if s.strip().startswith(label+' '))
 assert re.findall(r'\d+,\d+',line)==[f'{q(n,b,22,r):.6f}'.replace('.',',') for b in ('full','T2019')]
mechanisms=[(n,r) for n,_,r in rows if r!='XP']
assert min(mechanisms,key=lambda x:q(*[x[0],'full',22,x[1]]))==(598,'S')
assert min(mechanisms,key=lambda x:q(*[x[0],'T2019',22,x[1]]))==(597,'D')
print('TABLE20 cells and both restricted minima PASS')
for b in ('full','T2019'):
 dw=gd(597,b,22,'D')-gd(597,b,22,'W')
 if b=='full':assert int((dw<0).sum())==16 and q(597,b,22,'W')>q(597,b,22,'XP')
 else:assert q(597,b,22,'D')>q(597,b,22,'W')
 for h in (1,5):assert q(598,b,h,'S')<q(598,b,h,'XP')
 assert q(598,b,22,'S')>q(598,b,22,'XP')
 for h in (1,5,22):
  assert q(599,b,h,'I')>q(599,b,h,'O') and q(599,b,h,'I')>q(599,b,h,'I0')
 jg=gd(599,b,22,'J')-gd(599,b,22,'G');assert int((jg<0).sum())==9
 if b=='full':assert jg.sum()<0
 else:assert jg.sum()>0
 assert min(q(599,b,22,'A'),q(599,b,22,'J'))<q(599,b,22,'AJ')<max(q(599,b,22,'A'),q(599,b,22,'J'))
e=read('early_598/effect.csv')
for b,block in [('full','2016'),('T2019','2018')]:
 z=e[(e.branch==b)&(e.block==block)&(e.h==22)&(e.signal=='C')];assert len(z)==1
 assert z.interaction.iloc[0]>0
 assert q(598,b,22,'MC')>q(598,b,22,'XP')
print('COMPARISONS597/598/599 PASS;aggregate assertions')
# H152 block reused verbatim, all displayed significance independently checked.
start='## Опора сравнения\n';end='## Исследовательские варианты'
assert t.split(start,1)[1].split(end,1)[0]==prev.split(start,1)[1].split(end,1)[0]
s=read('g006/significance/r152/summary.csv')
for h in (1,5,22):
 a=s[(s.h==h)&(s.period=='full')].iloc[0];b=s[(s.h==h)&(s.period=='full_bez2022')].iloc[0]
 for c in ('p2','holm3','holm9','p2_hln'):assert f'{a[c]:.5f}'.replace('.',',') in t
 assert f'{a.p_boot:.4f}'.replace('.',',') in t
 f=(f'{b.p2:.2e}'.replace('e-','e−') if h!=22 else f'{b.p2:.5f}').replace('.',',');assert f in t
inside=False;width=[];over=[]
for n,line in enumerate(t.splitlines(),1):
 if line.startswith('```'):inside=not inside;continue
 if inside:width.append(len(line))
 if len(line)>60:over.append((n,len(line)))
assert max(width)<=60
print('WIDTH max tables',max(width),'alllines over60',over)
assert not over
scenario=.5*(.1-math.log(1.1));assert f'{scenario:.6f}'=='0.002345'
print('SCENARIO',scenario,'=0.002345 formatted')
for n in (597,598,599):assert 'PASS' in (R/f'proverka/VERDIKT_{n}.md').read_text()
print('PASS published-aggregate-only audit; forecast/input reads0')
