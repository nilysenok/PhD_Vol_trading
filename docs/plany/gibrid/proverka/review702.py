from pre702 import *
co=load(D/'comparison702.csv')
sc=load(D/'score702.csv')
q=co.merge(sc[sc.k==0],on=['branch','block','channel','h'],validate='one_to_one')
assert abs(q.W-q.own).max()<1.e-14
q['difference']=q.own-q.other
q['status']=q.own>1.e-10
q['better']=q.difference>1.e-10
v=q.loc[~q.block.str.contains('Q')].copy()
print(v.to_string(index=False,float_format='%.10e'))
print(q[q.h==22][['branch','block','channel','own','other','difference','minimum','wins','good']].to_string(index=False,float_format='%.9e'))
print(q[q.block.str.contains('Q')].groupby(['branch','h','channel'])[['status','better','good']].sum())
print('PASS')
