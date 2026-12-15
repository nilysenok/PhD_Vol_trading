from score655 import *
def get(tag):return load(D/(tag+'655.csv'))
p=get('params');cal=get('opened')
x=p[p.state==-1]
a=p[p.state!=-1].groupby(['branch','block','h','ticker'])
for val in ['donorN','donorK','donorT','donorU','localN','localK','localT','localU']:
 t=x.set_index(['branch','block','h','ticker'])[val]
 np.testing.assert_allclose(a[val].sum().loc[t.index],t,atol=1.e-10,rtol=0.)
for b in 'RGUE':
 assert ((p[b+'p']>0)&(p[b+'p']<1)&(p[b+'a']>0)&(p[b+'c']>0)).all()
assert abs((p.localK+1)/(p.localN+2)-p.Ep).max()<=1.e-14
for (br,blk),ss in cal.groupby(['branch','block']):
 states=ss[list(NAMES)].values
 assert ((states.min(1)>=0)|(states.max(1)==-1)).all()
 assert (states.max(1)<=3).all()
 print(br,blk,(states.max(1)>=0).sum(),np.unique(states,return_counts=True))
print('capped',get('counts').capped.sum())
print('cal',get('calibration'))
w=get('freeze').pivot(index=['branch','block','h'],columns='rule',values='sha256')
assert (w[['SC','VC','AC']].nunique(axis=1)==1).all()
print('PASS')
