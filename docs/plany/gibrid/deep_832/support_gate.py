"""Read frozen support-only arrays, no forecast loss."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.train832 import inputs,features
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'early_832'
support=pd.read_csv(ROOT/'early_830/support.csv')
OUT.mkdir(exist_ok=True)
ready=[]
for tag,yr in [('full',2016),('T2019',2018)]:
    data,anchor,blocks,ratio=inputs(tag,yr);s=data['s']
    blocks=np.array([str(yr) if pd.Timestamp(d).year==yr else str(pd.Period(d,freq='Q')) for d in s])
    for block in pd.unique(blocks):
        if block.startswith('2014'):continue
        now=blocks==block
        counts=support[(support.branch==tag)&(support.block==block)].sort_values('ticker')
        supported=counts.rows.to_numpy()>=22
        for k,h in enumerate((1,5,22)):
            design=features(data,ratio,k)
            c=design['C832'][now,:,-1]
            b=design['P832'][now,:,-2]
            d=design['D832'][now,:,-2]
            seen=data['ok'][now]
            different=np.max(np.where(seen,abs(c),0),axis=0)>1e-12
            different&=np.max(np.where(seen,abs(c-b),0),axis=0)>1e-12
            different&=np.max(np.where(seen,abs(c-d),0),axis=0)>1e-12
            names=int((supported&different).sum())
            ready.append(dict(branch=tag,block=block,h=h,names=names,rows=int(counts.rows.min()),
                              groups=int(counts.groups.min()),ready=int(names>=9 and counts.groups.min()>=22)))
gates=pd.DataFrame(ready);gates.to_csv(OUT/'readiness.csv',index=False)
summary=[]
for (tag,h),a in gates.groupby(['branch','h']):
    quarter=a.block.str.contains('Q')
    wins=int(a.loc[quarter,'ready'].sum());outer=int(a.loc[~quarter,'ready'].item())
    summary.append(dict(branch=tag,h=h,wins=wins,outer=outer,passed=int(wins*4>=quarter.sum()*3 and outer)))
pd.DataFrame(summary).to_csv(OUT/'gate.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
