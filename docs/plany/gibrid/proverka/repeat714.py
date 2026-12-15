from run714 import *
r=load(D/'rows714.csv')
keys=['branch','block','h','channel','ticker']
prior=load(D/'rows711.csv').set_index(keys).sort_index()
new=r[r.kind=='past'].set_index(keys).sort_index()
pd.testing.assert_index_equal(prior.index,new.index)
np.testing.assert_equal(prior.pairs.to_numpy(),new.pairs.to_numpy())
np.testing.assert_equal(prior[['c00','c01','c10','c11']].sum(axis=1).to_numpy(),new.n11.to_numpy())
for kind,dates in [('year',['2015','2016']),('past',[f'2015Q{j}' for j in range(1,5)])]:
 sub=r[(r.kind==kind)&r.block.isin(dates)].set_index(keys)
 pd.testing.assert_frame_equal(sub.loc['full'].sort_index(),sub.loc['T2019'].sort_index(),check_exact=True)
 print(kind,len(sub)//2)
print('K714 support',len(prior))
print('PASS')
