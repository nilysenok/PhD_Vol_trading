"""Independent reconstruction of every published R13 decision row."""
from pathlib import Path
import pandas as pd
from fractions import Fraction
HERE=Path(__file__).parent;OWN=HERE/'calc0';OTHER=HERE.parents[1]/'reserve/r13/out'
a=pd.read_csv(OWN/'R13_EARLY_LEDGER.csv',float_precision='round_trip',keep_default_na=False)
summary=pd.read_csv(OWN/'decision.csv',keep_default_na=False)
b=pd.read_csv(OTHER/'decision.csv',float_precision='round_trip',keep_default_na=False)
expected=[]
for (branch,block),group in a.groupby(['branch','block'],sort=False):
 external=block in ('2016','2018');ct=group[group.kind.eq('contrast')].set_index('rule')
 for hyp,rules in {'A':['A/U','A/TA'],'B':['B/A','B/TB'],'C':['C/B','C/TC','C/A']}.items():
  statuses=[]
  def emit(rule,test,value,status):
   expected.append(dict(branch=branch,block=block,h=22,mechanism=hyp,rule=rule,test=test,value=value,status=status));statuses.append(status)
  for rule in rules:
   r=ct.loc[rule];changed=int(r.changed);wins=int(r.wins);available=changed>0
   emit(rule,'affected',changed,'pass' if available else 'unavailable')
   for test in (['m17','J','within'] if external else ['m17','J']):
    sign=int(r['sign_'+test]);emit(rule,test,r[test],'unavailable' if not available else ('pass' if sign>0 else 'fail'))
   if rule=='C/TC':
    v=float(r.eligible_gain);emit(rule,'nondegenerate_gain',v,'unavailable' if not available else ('pass' if v>0 else 'fail'))
   if external:emit(rule,'wins',wins,'insufficient_support' if changed<9 else ('pass' if wins>=9 else 'fail'))
  status='unavailable' if 'unavailable' in statuses else ('insufficient_support' if 'insufficient_support' in statuses else ('pass' if all(s=='pass' for s in statuses) else 'fail'))
  expected.append(dict(branch=branch,block=block,h=22,mechanism=hyp,rule='',test='block',value='',status=status))
for hyp in ('A','B','C'):
 for branch in ('E2016','E2018'):
  r=summary.loc[summary.hyp.eq(hyp)&summary.branch.eq(branch)].iloc[0]
  status='unavailable' if r.available<r.required else ('pass' if r.passed>=r.required else 'fail')
  for test,value in [('wins',r.passed),('available',r.available)]:expected.append(dict(branch=branch,block='internal',h=22,mechanism=hyp,rule='',test=test,value=value,status=status))
 accept=bool(summary.loc[summary.hyp.eq(hyp),'accept'].all())
 expected.append(dict(branch='both',block='all',h=22,mechanism=hyp,rule='',test='admission',value=int(accept),status='pass' if accept else 'fail'))
e=pd.DataFrame(expected);e.to_csv(HERE/'aligned_decision.csv',index=False,float_format='%.17g')
k=['branch','block','h','mechanism','rule','test'];e=e.set_index(k).sort_index();b=b.set_index(k).sort_index();assert e.index.equals(b.index)
assert (e.status==b.status).all(),pd.concat([e.status,b.status],axis=1).loc[e.status.ne(b.status)]
maximum=0.
for key in e.index:
 x,y=e.loc[key,'value'],b.loc[key,'value']
 if x=='':assert y==''
 else:
  d=abs(float(x)-float(y));maximum=max(maximum,d);assert d<1e-12,(key,x,y)
# Published ledger signs must agree with exact independent signs, including zeros.
other=pd.read_csv(OTHER/'R13_EARLY_LEDGER.csv',float_precision='round_trip',keep_default_na=False)
keys=['branch','block','h','kind','rule','ticker'];q=a.merge(other,on=keys,suffixes=('_own','_other'),validate='one_to_one');q=q[q.kind.ne('loss')]
count=0
for field in ('m17','day','within','P','J','D0','residual','gain','harm'):
 for key,sign,value in zip(q[keys].itertuples(index=False,name=None),q['sign_'+field],q[field+'_other']):
  actual=int(float(value)>0)-int(float(value)<0)
  assert actual==int(sign),(field,key,sign,value)
  count+=1
pd.DataFrame([dict(decision_rows=len(e),numeric_max=maximum,strict_signs=count,status='PASS')]).to_csv(HERE/'criteria_comparison.csv',index=False)
print('PASS',len(e),'decisions',count,'strict signs','max',maximum)
