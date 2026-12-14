"""Post-freeze-only reference check, explicit names avoid raw_C column collision."""
from pathlib import Path
from decimal import Decimal
import numpy as np
import pandas as pd
from statistics import load
HERE=Path(__file__).resolve().parent
p=load();old=pd.read_csv(HERE.parent/'r6/INDEPENDENT.csv',usecols=['ticker','date','C','I','raw_C','raw_I','a','lower','upper'],dtype={c:str for c in ['C','I','raw_C','raw_I','a','lower','upper']},parse_dates=['date']).rename(columns={c:'r6_'+c for c in ['C','I','raw_C','raw_I','a','lower','upper']});m=p.loc[p.anchor.eq('K14')].merge(old,on=['ticker','date'],validate='one_to_one');maximum=0.
for left,right in [('raw_V','r6_raw_C'),('clip_V','r6_C'),('raw_I','r6_raw_I'),('clip_I','r6_I'),('a','r6_a'),('lower','r6_lower'),('upper','r6_upper')]:
 x=np.array([float(v) for v in m[left]]);y=np.array([float(Decimal(v)) for v in m[right]]);np.testing.assert_allclose(x,y,rtol=1e-10,atol=0);maximum=max(maximum,float(np.max(np.abs(x/y-1))))
print('PASS R6 repetitions after forecast freeze:',len(m)*7,'values; max_relative',maximum)
