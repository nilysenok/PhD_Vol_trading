"""Independent extension summary of 720 published formulas, no new scores."""
from pathlib import Path
import importlib.util
import json
import csv
from collections import Counter
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked_svod',Path(__file__).with_name('svod_150_254.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
ROOT,PERIODS,HS=old.ROOT,old.PERIODS,old.HS

def counters(frame):
 out={f'level{k}':int(frame[f'level{k}'].sum()) for k in range(4)}
 out.update(all_full_goals=int(frame.goals_full.eq(3).sum()),any_test_goal=int(frame.goals_test.gt(0).sum()),
  improve_full=int(frame.improve_full.sum()),improve_test=int(frame.improve_test.sum()),improve_all=int(frame.improve_all.sum()))
 out.update(better=int(frame.better.sum()),worse=int(frame.worse.sum()),equal=int(frame.equal.sum()))
 return out

def audit():
 table=old.read(ROOT/'SVOD_150_389.csv').set_index(['round','rule'])
 assert len(table)==720 and table.index.is_unique
 reference=old.read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 base=np.array([reference.loc[(period,h,'H152_P22'),'m17'] for period in PERIODS[:2] for h in HS])
 rows=[];expected=[];maximum=0.;maximum_delta=0.
 for n in range(150,390):
  scores=old.read(ROOT/f'krug_{n}/REZ.csv');tests=old.read(ROOT/f'krug_{n}/DM_BENCHMARKS.csv')
  rules=sorted(scores.pravilo.unique());assert len(rules)==3
  for rule in rules:
   key=(n,rule);expected.append(key);stored=table.loc[key]
   score=scores.loc[scores.pravilo.eq(rule)].set_index(['period','h']);assert len(score)==12 and score.index.is_unique
   assert set(score.index)=={(period,h) for period in PERIODS for h in HS}
   values=[]
   for period in PERIODS:
    for h in HS:
     own=float(score.loc[(period,h),'m17']);name=f'{period}_h{h}'
     np.testing.assert_allclose(own,stored[name],rtol=1e-12,atol=1e-14)
     maximum=max(maximum,abs(own-stored[name]))
     if period in PERIODS[:2]:values.append(own)
   tests=tests.copy()
   subset=tests.loc[tests.pravilo.eq(rule)&tests.period.eq('full')&tests.benchmark.eq('harj')].set_index('h').loc[list(HS)]
   assert len(subset)==3 and subset.index.is_unique
   ownflags=old.flags(values,subset.p2.to_numpy(),subset.mean_d.to_numpy(),base)
   for name,value in ownflags.items():assert stored[name]==value,(key,name,value,stored[name])
   rows.append(dict(round=n,rule=rule,**ownflags))
   for j,(period,h) in enumerate((p,h) for p in PERIODS[:2] for h in HS):
    value=values[j]-base[j];saved=stored[f'delta_{period}_h{h}']
    np.testing.assert_allclose(value,saved,rtol=1e-12,atol=1e-14)
    maximum_delta=max(maximum_delta,abs(value-saved))
 assert set(expected)==set(table.index)
 previous=old.read(ROOT/'SVOD_150_359.csv').set_index(['round','rule']).sort_index()
 retained=table.loc[table.index.get_level_values('round')<=359].sort_index()
 pd.testing.assert_frame_equal(previous,retained,check_exact=True)
 own=pd.DataFrame(rows).set_index(['round','rule'])
 assert counters(own)==counters(table)
 assert (own.better+own.worse+own.equal).eq(6).all()
 assert own.improve_all.eq(own.improve_full&own.improve_test).all()
 print('PASS 720 formulas x 12 existing scores = 8640 values; 4320 deltas; strict flags and exact equality counts')
 print('maximum score difference',maximum,'maximum delta difference',maximum_delta)
 print('PASS 630 earlier summary rows exactly retained')
 print(json.dumps(counters(own),ensure_ascii=False,sort_keys=True))
 # Exact textual tuples, without rounding or tolerance merging.
 with (ROOT/'SVOD_150_389.csv').open(newline='') as stream:raw=list(csv.DictReader(stream))
 six=[f'{period}_h{h}' for period in PERIODS[:2] for h in HS]
 tuples=[tuple(row[col] for col in six) for row in raw]
 counts=Counter(tuples)
 raw_by_key={(int(row['round']),row['rule']):tuple(row[col] for col in six) for row in raw}
 assert len(raw_by_key)==720 and len(tuples)==720
 # Match each textual tuple to its original REZ serialization independently.
 original=[];lexical_differences=0
 for n in range(150,390):
  with (ROOT/f'krug_{n}/REZ.csv').open(newline='') as stream:scores=list(csv.DictReader(stream))
  for rule in sorted({row['pravilo'] for row in scores}):
   mapping={(row['period'],int(row['h'])):row['m17'] for row in scores if row['pravilo']==rule}
   value=tuple(mapping[(period,h)] for period in PERIODS[:2] for h in HS)
   original.append(value)
   lexical_differences+=sum(a!=b for a,b in zip(value,raw_by_key[(n,rule)]))
 assert Counter(original)==counts,('source text tuples differ',lexical_differences)
 unique_rows=[dict(round=row['round'],rule=row['rule'],tuple_id=sorted(counts).index(value)+1,multiplicity=counts[value]) for row,value in zip(raw,tuples)]
 pd.DataFrame(unique_rows).to_csv(ROOT/'proverka/SVOD_150_389_UNIQUE.csv',index=False)
 print('PASS text CSV six-M17 tuples: unique',len(counts),'total',len(tuples),'duplicate rows',len(tuples)-len(counts),'max multiplicity',max(counts.values()),'source lexical differences',lexical_differences)
 print('multiplicity histogram',json.dumps(dict(sorted(Counter(counts.values()).items()))))
 for key in own.index[own.improve_all]:
  row=table.loc[key]
  print('ALL_SIX_IMPROVED',key,json.dumps({name:row[name].item() if hasattr(row[name],'item') else row[name] for name in table.columns if name.startswith('delta_') or name in ('beats_best','targets','level0','level1','level2','level3')},ensure_ascii=False,sort_keys=True))
 print('PASS no new forecasts, losses, openings or choice')

if __name__=='__main__':audit()
