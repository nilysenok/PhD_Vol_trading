"""Independent summary of already published 315 rules, without selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PERIODS=('full','T2019','full_bez2022','extended');HS=(1,5,22)
GOAL=np.array([.292,.469,.678,.207,.293,.310])
BEST=np.array([.359757280,.625507042,.801045774,.267570013,.371057232,.396869753])

def flags(values,p,advantage,base):
 v=np.asarray(values);d=v-np.asarray(base)
 return dict(beats_best=int(np.sum(v<BEST)),targets=int(np.sum(v<=GOAL)),
  level0=bool(np.all(v<BEST)),level1=bool(np.all(v[:3]<=[.3,.6,.7])),
  level2=bool(np.max(p)<.01 and np.all(np.asarray(advantage)>0)),level3=bool(np.all(v<=GOAL)),
  better=int(np.sum(d<0)),worse=int(np.sum(d>0)),equal=int(np.sum(d==0)),
  improve_full=bool(np.all(d[:3]<0)),improve_test=bool(np.all(d[3:]<0)),improve_all=bool(np.all(d<0)),
  goals_full=int(np.sum(v[:3]<=GOAL[:3])),goals_test=int(np.sum(v[3:]<=GOAL[3:])))

def read(path):return pd.read_csv(path,float_precision='round_trip')

def audit():
 table=read(ROOT/'SVOD_150_254.csv').set_index(['round','rule']);assert len(table)==315 and table.index.is_unique
 reference=read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 base=np.array([reference.loc[(p,h,'H152_P22'),'m17'] for p in PERIODS[:2] for h in HS])
 expected=[];maximum=0.
 for n in range(150,255):
  scores=read(ROOT/f'krug_{n}/REZ.csv');tests=read(ROOT/f'krug_{n}/DM_BENCHMARKS.csv')
  rules=sorted(scores.pravilo.unique());assert len(rules)==3
  for rule in rules:
   key=(n,rule);expected.append(key);stored=table.loc[key]
   s=scores.loc[scores.pravilo.eq(rule)].set_index(['period','h']);assert len(s)==12 and s.index.is_unique
   values=[]
   for period in PERIODS:
    for h in HS:
     own=float(s.loc[(period,h),'m17']);name=f'{period}_h{h}'
     np.testing.assert_allclose(own,stored[name],rtol=1e-12,atol=1e-14)
     maximum=max(maximum,abs(own-stored[name]))
     if period in PERIODS[:2]:values.append(own)
   t=tests.loc[tests.pravilo.eq(rule)&tests.period.eq('full')&tests.benchmark.eq('harj')].set_index('h').loc[list(HS)]
   assert len(t)==3 and t.index.is_unique
   ownflags=flags(values,t.p2.to_numpy(),t.mean_d.to_numpy(),base)
   for name,value in ownflags.items():assert stored[name]==value,(key,name,value,stored[name])
   for j,(period,h) in enumerate((p,h) for p in PERIODS[:2] for h in HS):
    np.testing.assert_allclose(values[j]-base[j],stored[f'delta_{period}_h{h}'],rtol=1e-12,atol=1e-14)
 assert set(expected)==set(table.index)
 counters={f'level{k}':int(table[f'level{k}'].sum()) for k in range(4)}
 counters.update(all_full_goals=int(table.goals_full.eq(3).sum()),any_test_goal=int(table.goals_test.gt(0).sum()),
  improve_full=int(table.improve_full.sum()),improve_test=int(table.improve_test.sum()),improve_all=int(table.improve_all.sum()))
 assert counters==dict(level0=188,level1=315,level2=0,level3=0,all_full_goals=298,any_test_goal=0,improve_full=13,improve_test=8,improve_all=0)
 print('PASS 315 rules x 12 existing scores; 1890 deltas; strict signs/goals/flags; max score difference',maximum)
 print(json.dumps(counters,ensure_ascii=False,sort_keys=True))
 for key in [(227,'H227_P5'),(230,'H230_P22')]:
  print('REFERENCE_COMPARISON',key,json.dumps({name:float(table.loc[key,name]) for name in table.columns if name.startswith('delta_')},ensure_ascii=False))
 text=(ROOT/'ADAPTACIYA_150_254.md').read_text()
 for rule,n in [('H152_P22',152),('H230_P22',230),('H227_P5',227)]:
  scores=read(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo'])
  for j,(period,h) in enumerate((p,h) for p in PERIODS[:2] for h in HS):
   value=float(scores.loc[(period,h,rule),'m17'])
   assert f'{value:.6f}'.replace('.',',') in text
   if n==227:assert f'{value-GOAL[j]:+.6f}'.replace('.',',').replace('-','−') in text
  if n==227:
   for period in PERIODS[2:]:
    for h in HS:assert f'{scores.loc[(period,h,rule),"m17"]:.6f}'.replace('.',',') in text
   tests=read(ROOT/'krug_227/DM_BENCHMARKS.csv')
   for row in tests.loc[tests.pravilo.eq(rule)&tests.benchmark.eq('harj')].itertuples():
    for col in ('p2','p2_holm3_harj','p2_holm9'):
     value=getattr(row,col)
     expected=(f'{value:.5f}' if value>=1e-5 else f'{value:.2e}').replace('.',',').replace('e-','e−').replace('e−0','e−')
     assert expected in text,(row.period,row.h,col,expected)
 print('PASS ADAPTACIYA examples, six goal deviations and full/without2022 benchmark p/Holm values')
 print('PASS no new forecasts, losses, openings or choice')

if __name__=='__main__':audit()
