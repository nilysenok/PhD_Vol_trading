"""Last source session independent of missing future labels, K583 §14."""
import krug580 as m
import pandas as pd
import numpy as np
from pandas.testing import assert_frame_equal
m.EARLY_APPROVED=True
def run():
  start=pd.Timestamp('2016-01-01')
  original=m.read_raw('2016-12-31')
  long=m.read_raw('2018-12-31')
  data=m.pairs(long)
  source=m.CALENDAR[id(original)]
  date=source.date.max()
  assert_frame_equal(source,m.CALENDAR[id(long)].query('date<=@date').reset_index(drop=True),check_exact=True)
  model=m.fit(data,start)
  visible=m.fit(m.pairs(original),start)
  for h in m.H:
    q=source[source.date.eq(date)].copy()
    assert len(q)==17
    query=q.assign(h=h)
    first=m.groups(q,visible,h)
    second=m.groups(m.CALENDAR[id(long)].query('date==@date'),model,h)
    for left,right in zip(first[1:],second[1:]):np.testing.assert_array_equal(left,right)
    assert len(first[0])==17
    ref=m.apply(query,q,model,np.ones(17))
    assert ref[3].all()
    for omitted in range(len(q)):
      p=query.drop(query.index[omitted])
      mask=np.delete(np.arange(17),omitted)
      for full,partial in zip(ref,m.apply(p,q,model,np.ones(len(p)))):
        np.testing.assert_array_equal(full[mask],partial)
    print('PASS 2016 final s',date,h,'independent of suffix and all 17 single omissions')
if __name__=='__main__':run()
