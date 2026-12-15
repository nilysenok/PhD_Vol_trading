from run716 import *
seal('FREEZE716.txt')
r=load(D/'rows716.csv');m=load(D/'masks716.csv');s=load(D/'support716.csv');g=load(D/'gate716.csv');x=load(D/'decisions716.csv')
k=['branch','block','h','channel','ticker']
new=r[r.kind=='past'].set_index(k).sort_index()
old=load(D/'rows711.csv').set_index(k).sort_index()
np.testing.assert_equal(new.pairs.to_numpy(),old.pairs.to_numpy())
for i in range(3):np.testing.assert_equal(new[[f'x{i}j{j}' for j in range(1,16)]].sum(1).to_numpy(),old[[f'c{i}{j}' for j in range(3)]].sum(1).to_numpy())
for frame in (m,r):
 for kind,dates in [('year',['2015','2016']),('past',[f'2015Q{j}' for j in range(1,5)])]:
  sub=frame[(frame.kind==kind)&frame.block.isin(dates)].set_index(k if 'channel' in frame else ['branch','block','h','ticker'])
  pd.testing.assert_frame_equal(sub.loc['full'].sort_index(),sub.loc['T2019'].sort_index(),check_exact=True)
  print(kind,len(sub)//2)
def ys(x):return x[(x.kind=='year')&(x.branch=='T2019')]
a=ys(m).groupby(['block','h']).sum(numeric_only=True)
print(a.to_string())
t=ys(r).copy()
for j in range(1,16):t[f'j{j}']=t[[f'x{i}j{j}' for i in range(3)]].sum(axis=1)
t['definite']=t.j1+t.j2+t.j4+t.j8
t['unknown']=t.pairs-t.definite
print(t.groupby(['block','h','channel'])[['pairs','definite','unknown','j1','j2','j4','j8']].sum().to_string())
print(x[(x.branch=='T2019')&(x.h==22)].to_string(index=False))
print('PASS')
