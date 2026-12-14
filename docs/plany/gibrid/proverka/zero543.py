"""K546A exact arguments of early training fits; no assessment metrics."""
import krug543 as m
from krug543 import pd
m.EARLY_APPROVED=True
for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
 raw=m.read_raw(f'{year}-12-31');pairs=m.attach(raw,m.control.pairs(raw))
 cuts=[q.start_time for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[pd.Timestamp(f'{year}-01-01')]
 for cutoff in cuts:m.fit(pairs,cutoff)
 print('CHECKED',branch,len(cuts),'fits',flush=True)
result=pd.DataFrame(m.RESPONSE_CALLS)
result.to_csv(m.ROOT/'proverka/RESPONSE_CALLS_EARLY_543.csv',index=False)
assert not result.changed.any()
print('PASS early exact arguments',len(result),'calls; eligible old zero branches',int(result.legacy_branch.sum()),'differing replies',int(result.changed.sum()),flush=True)
