from pre722 import *
frozen('FREEZE722.txt')
q=load(D/'params722.csv')
for col in ['G','P']:
 v=q[col];e=q['grad'+col]
 assert (v.abs()<=.5).all()
 print('KKT',col,e.abs().max(),(v.abs()==.5).sum())
 assert np.all(np.where(v.abs()<.5,e.abs()<1e-10,e*v<=1e-10))
np.testing.assert_equal(q.weight.to_numpy(),(q.I/(22+q.I)).to_numpy())
assert ((q.theta<=q[['G','P']].max(1)+1e-15)&(q.theta>=q[['G','P']].min(1)-1e-15)).all()
assert len(q)==16*17*12
p=load(D/'ledger722.csv')
o=load(D/'ledger719.csv')
idx=['branch','block','h','rule']
pd.testing.assert_frame_equal(p[p.rule.isin(RULES[:5])].set_index(idx),o[o.rule.isin(RULES[:5])].set_index(idx),check_exact=True)
z=load(D/'freeze722.csv');prev=load(D/'freeze618.csv')
z=z[z.rule.isin(RULES[:5])].set_index(idx).sort_index()
assert len(z)==270 and z.sha256.equals(prev.set_index(idx).loc[z.index].sha256)
assert (p.groupby(['branch','block','h']).n.nunique()==1).all()
v=p[p.rule=='XP'].pivot(index=['branch','block'],columns='h',values='n')
print(v.to_string());assert (v[1]>v[5]).all() and (v[5]>v[22]).all()
check(p.pivot(index=['branch','block','h'],columns='rule',values='loss').loc[(slice(None),'2015Q1',slice(None)),RULES[5:]].std(axis=1).to_numpy(),0)
print('PASS')
