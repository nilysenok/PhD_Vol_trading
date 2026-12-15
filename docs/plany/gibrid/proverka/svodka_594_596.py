"""Audit published aggregate CSVs only; never loads forecasts or inputs."""
from pathlib import Path
import math,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
report=(ROOT/'OTCHET_krugi_594_596.md').read_text()
old=(ROOT/'OTCHET_krugi_591_593.md').read_text()
def read(path):return pd.read_csv(ROOT/path,float_precision='round_trip',dtype={'block':str})
L={n:read(f'early_{n}/ledger.csv') for n in (594,595,596)}
def q(n,b,h,r):
 x=L[n];z=x[(x.branch==b)&(x.block==('2016' if b=='full' else '2018'))&(x.h==h)&(x.rule==r)]
 assert len(z)==1,(n,b,h,r,len(z));return float(z.loss.iloc[0])
for n,attempts,forecasts in [(594,648,924120),(595,594,847110),(596,1188,1694220)]:
 assert len(L[n])==attempts
 assert int((L[n].days*17).sum())==forecasts
 d=read(f'early_{n}/decision.csv');assert len(d)==18 and not d.passed.any()
 assert str(attempts) in report and str(forecasts) in report
 print('COUNTS',n,attempts,forecasts,'admission0/18')
assert sum(len(x) for x in L.values())==2430
assert '43227' in old and 43227+2430==45657
for v in ('24147','2102/2048','6326/6198'):
 assert v in old and v in report
assert '0/0' in report
items=[(594,'B','B'),(594,'XP','XP'),(594,'594 перекрытие A','A'),(594,'594 точность G','G'),(594,'594 две сетки C','C'),(595,'595 пары E','E'),(595,'595 смена знака R','R'),(595,'595 время T','T'),(596,'596 родитель RW','RW'),(596,'596 долгий RP','RP'),(596,'596 временный RZ','RZ'),(596,'596 разброс RD','RD')]
for n,label,r in items:
 line=next(s for s in report.splitlines() if s.strip().startswith(label+' '))
 vals=re.findall(r'\d+,\d+',line)
 expected=[f'{q(n,b,22,r):.6f}'.replace('.',',') for b in ('full','T2019')]
 assert vals==expected,(label,vals,expected)
print('TABLE all24 early cells exact formatted')
for h in (1,5,22):
 assert q(594,'full',h,'A')>q(594,'full',h,'XP') and q(594,'T2019',h,'A')>q(594,'T2019',h,'XP')
 assert q(594,'full',h,'G')<q(594,'full',h,'XP') and q(594,'T2019',h,'G')>q(594,'T2019',h,'XP')
 assert q(594,'full',h,'C')>q(594,'full',h,'XP') and q(594,'T2019',h,'C')<q(594,'T2019',h,'XP')
for b in ('full','T2019'):
 assert q(595,b,22,'R')<q(595,b,22,'RD')
 assert q(595,b,22,'E')>q(595,b,22,'ED') and q(595,b,22,'T')>q(595,b,22,'TD')
assert q(595,'T2019',22,'R')>q(595,'T2019',22,'XP') and q(595,'T2019',22,'R')>q(595,'T2019',22,'RF')
g=read('early_594/groups.csv');z=g[(g.branch=='T2019')&(g.h==22)&(g.rule=='C')&(g.axis=='month')&(g.key.astype(str)=='2018-03')]
# Initial audit stopped here: groups dq is vs B, not XP.
zp=g[(g.branch=='T2019')&(g.h==22)&(g.rule=='XP')&(g.axis=='month')&(g.key.astype(str)=='2018-03')]
assert len(z)==len(zp)==1 and f'{float(zp.dq.iloc[0])-float(z.dq.iloc[0]):.6f}'=='0.015263'
assert f'{q(594,"T2019",22,"XP")-q(594,"T2019",22,"C"):.6f}'=='0.007262'
p=read('early_595/params.csv');z=p[(p.branch=='full')&(p.block=='2016')&p.signal.isin(['R','RD'])]
assert f'{100*z.share.max():.2f}'=='96.81'
g=read('early_596/gains.csv');assert len(g)==162
for b,block in [('full','2016'),('T2019','2018')]:
 for sig in ('P','Z','D'):
  z=g[(g.branch==b)&(g.block==block)&(g.h==22)&(g.signal==sig)]
  assert len(z)==1
  a=z.iloc[0];assert a.revision>0 and a.residual<0 and abs(a.residual)>a.revision and a.gain<0
z=g[(g.branch=='T2019')&(g.block=='2018')&(g.h==1)&(g.signal=='Z')].iloc[0]
assert abs(z.gain-.000029)<.000001 and abs(z.best_s-.000035)<.000001
assert q(596,'T2019',22,'RJ')>q(596,'T2019',22,'RP') and q(596,'T2019',22,'RJ')>q(596,'T2019',22,'RZ')
print('CLAIMS direction, sensitivity, concentration, gains PASS')
# Historical benchmark block must be byte-identical to previous report.
a=report.split('## Опора сравнения\n',1)[1].split('## Исследовательские варианты',1)[0]
b=old.split('## Опора сравнения\n',1)[1].split('## Разработка на одних и тех же метках',1)[0]
assert a==b
s=read('g006/significance/r152/summary.csv')
for h in (1,5,22):
 v=s[(s.h==h)&(s.period=='full')].iloc[0];ex=s[(s.h==h)&(s.period=='full_bez2022')].iloc[0]
 for c in ('p2','holm3','holm9','p2_hln'):
  assert f'{v[c]:.5f}'.replace('.',',') in report
 assert f'{v.p_boot:.4f}'.replace('.',',') in report
 fmt=(f'{ex.p2:.2e}'.replace('e-','e−') if h!=22 else f'{ex.p2:.5f}').replace('.',',')
 assert fmt in report,(h,fmt)
print('BENCHMARK prior block exact; DM/HLN/Holm/bootstrap all15 full and3ex cells PASS')
# Display-only target deltas reproduced from prior published values.
for val,target,delta in [(.286390,.292,-.005610),(.452791,.469,-.016209),(.604300,.678,-.073700),(.226264,.207,.019264),(.328629,.293,.035629),(.391451,.310,.081451)]:assert abs((val-target)-delta)<1e-15
inside=False;width=[];allwidth=[]
for n,line in enumerate(report.splitlines(),1):
 if line.startswith('```'):inside=not inside;continue
 if len(line)>60:allwidth.append((n,len(line)))
 if inside:width.append(len(line))
assert max(width)<=60,(max(width),allwidth)
print('WIDTH table max',max(width),'alllines_over60',allwidth)
print('SCENARIO .25*(1.2-1-log(1.2))=',.25*(.2-math.log(1.2)))
print('PASS published-aggregate audit only; zero forecast/input reads')
