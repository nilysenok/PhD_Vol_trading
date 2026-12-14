"""Verify already registered R7 narrative numbers; no new prediction or slice."""
from pathlib import Path
from decimal import Decimal
import re,json
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';text=(DOC/'g006/reserve/R7_FINDINGS.md').read_text();c=pd.read_csv(HERE/'CONTRASTS.csv',dtype=str);t=pd.read_csv(HERE/'TESTS.csv',dtype=str);con=pd.read_csv(HERE/'CONCENTRATION.csv',dtype=str);edges=pd.read_csv(HERE/'EDGES.csv',dtype=str);ZERO=Decimal('1e-55')
def value(anchor,scale,pair,part='total',quarter='0',ticker='M17'):
 return Decimal(c.loc[c.anchor.eq(anchor)&c.scale.eq(scale)&c.contrast.eq(pair)&c.part.eq(part)&c.quarter.eq(quarter)&c.ticker.eq(ticker),'gain'].iloc[0])
anchor=scale=None;tables=0
for line in text.splitlines():
 if line.startswith('К14 '):anchor='K14'
 if line.startswith('К11 '):anchor='K11'
 if line=='До ограничения':scale='raw'
 if line=='После ограничения':scale='clip'
 match=re.match(r'^(V|X|N|A)→(A|B|C)\s+(.+)$',line)
 if not match:continue
 left,right,tail=match.groups();pair=('Xmean' if left=='X' else left)+'_'+right;v=tail.replace('−','-').replace(',','.').split();assert len(v)==5
 for part,printed in zip(['total','day','within'],v[:3]):assert abs(value(anchor,scale,pair,part)-Decimal(printed))<=Decimal('.0000005')
 row=t.loc[t.anchor.eq(anchor)&t.scale.eq(scale)&t.contrast.eq(pair)&t.part.eq('total')].iloc[0];assert int(v[3])==int(row.quarters) and int(v[4])==int(row.names);tables+=1
assert tables==20
wins={'ALRS','HYDR','LSRG','MOEX','MTLR','OGKB','RTKM','TATN'}
for a in ['K14','K11']:
 x=c.loc[c.anchor.eq(a)&c.scale.eq('clip')&c.contrast.eq('V_A')&c.part.eq('total')&c.quarter.eq('0')&c.ticker.ne('M17')];assert set(x.loc[x.gain.map(Decimal)>ZERO,'ticker'])==wins
for name,v in [('OGKB','.07153'),('MTLR','.04449'),('MGNT','-.00985')]:assert abs(value('K14','clip','V_A',ticker=name)-Decimal(v))<=Decimal('.000005')
for a,v in [('K14','.0509'),('K11','.0416')]:assert abs(Decimal(con.loc[con.anchor.eq(a)&con.scale.eq('clip')&con.contrast.eq('V_A'),'top_share'].iloc[0])-Decimal(v))<=Decimal('.00005')
assert c.loc[c.scale.eq('raw')&c.contrast.eq('I_N')&c.part.eq('within'),'gain'].map(Decimal).abs().le(ZERO).all()
for a,v in [('K14','.013434'),('K11','.015176')]:
 assert abs(value(a,'clip','V_N')-Decimal(v))<=Decimal('.0000005');r=t.loc[t.anchor.eq(a)&t.scale.eq('clip')&t.contrast.eq('V_N')&t.part.eq('total')].iloc[0];assert int(r.names)==12
 assert value(a,'clip','N_A',quarter='2')<0 and value(a,'clip','N_A',quarter='3')<0 and value(a,'clip','N_A',quarter='4')>0
 for s in ['raw','clip']:assert value(a,s,'A_B','day')>0 and value(a,s,'A_B','within')<0
 for q in ['2','3','4']:assert value(a,'clip','A_C',quarter=q)<=ZERO
for a,v in [('K14','-.005564'),('K11','-.005515')]:assert abs(value(a,'clip','A_B',quarter='4')-Decimal(v))<=Decimal('.0000005')
for a,rule,v in [('K14','B','4.44'),('K14','C','21.05'),('K11','B','4.61'),('K11','C','21.44')]:
 x=edges.loc[edges.quarter.eq('3')&edges.anchor.eq(a)&edges.rule.eq(rule),'ess'].map(Decimal);assert abs(min(x)-Decimal(v))<=Decimal('.005')
assert t.loc[t.contrast.eq('Xmean_A')&t.part.isin(['total','within']),'passed'].eq('True').all();assert t.loc[t.contrast.eq('Xmean_A')&t.part.isin(['total','within']),'quarters'].eq('3').all()
groups=pd.read_csv(HERE/'GROUPS.csv');assert groups.complete.all() and groups.n.eq(17).all();checks=json.loads((HERE/'SOLVER.json').read_text());assert {r['quarter']:r['T'] for r in checks}=={2:38,3:102,4:167}
print('PASS findings:20 table rows,8 winning names on both anchors, zero raw within I_N, projection signs, ESS/concentration and support claims; no new outcomes or rules')
