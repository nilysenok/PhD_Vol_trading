"""Recompute support by data frame grouping, check all pair tables by exact frequency."""
from score607 import *
h=load(D/'dates607.csv.gz')
valid=h[h.H>=0].copy()
invalid=h[h.H<0]
assert (invalid[['mask','peers','hits','ends','both']]==0).all().all()
valid['one']=1;valid['hd']=valid.H*valid.D
valid['bit']=valid.ticker.map({name:1<<i for i,name in enumerate(NAMES)})
cols=['bit','one','H','D','hd']
others=valid.groupby(['branch','block','h','s','w','v'])[cols].transform('sum')-valid[cols]
np.testing.assert_array_equal(others.values,valid[['mask','peers','hits','ends','both']].values)
print('support',len(valid),'bad H',len(invalid),'too few',sum(valid.peers<12))
print(valid.groupby(['h','peers']).size())
# Ordered distinct pairs. For joint ones count D_j available to each H_i by active mask.
h1=valid[valid.peers>=12].copy()
ncheck=0
for key,frame in h1.groupby(['branch','block','h','s','w','v']):
 m=frame.peers.iloc[0]
 src=frame.H.to_numpy();target=frame.D.to_numpy()
 mat=src[:,None]*target[None,:]
 np.fill_diagonal(mat,0)
 expected=mat.sum()-mat.sum(0)-mat.sum(1)
 np.testing.assert_array_equal(expected,frame.hits*frame.ends-frame.both)
 diff=((src[:,None]-src[None,:])*(target[:,None]-target[None,:])).sum(1)
 np.testing.assert_array_equal(diff,m*src*target-frame.hits*target-frame.ends*src+frame.both)
 ncheck+=len(frame)
print('PASS ordered donors and identity',ncheck)
