from score653 import *
def get(tag):return load(D/(tag+'653.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['SR','VR','AR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['SR','VR','AR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
d=get('decision')
assert not d.passed.any() and not d.outer.any()
assert get('support').active.sum()==126
z=c.set_index(['block','h','signal'])
n16=names('2016',22);n18=names('2018',22)
print('differences from controls 1e6')
for (block,h),row in loss.iterrows():
 for j in 'SVA':
  print(block,h,j,*[round((row[j+k]-row[j+'R'])*1e6,5) for k in 'LEGUC'])
print('components')
print(z[['mean_b','within_date','between_date','level','cost']]*1e6)
print('names,month and t')
print(n16,n18)
print('activity')
print(load(D/"params653.csv.gz").groupby(['block','h','rule']).capped.sum().unstack())
