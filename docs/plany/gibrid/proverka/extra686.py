from score686 import *
def ext(tag):
 r=load(D/(tag+'686.csv'));return r[~r.block.str.contains('Q')]
p=ext('ledger').pivot(index=['block','h'],columns='rule',values='loss')
u=p[['SE','SC','SR','VR','AR']].rsub(p.XP,axis=0)*1.e6
c=ext('decomposition').pivot(index=['block','h'],columns='signal',values='cost')*1.e6
print(u.to_string(float_format='%.8f'))
print(c.to_string(float_format='%.8f'))
for b,q in ext('graph').query('h==22').groupby('block'):
 print(b)
 for ch in 'SVA':
  w=q[ch+'W']
  f=q[ch+'max']-q[ch+'min']
  print(ch,'range',q[ch+'min'].min(),q[ch+'max'].max(),'span',f.min(),f.median(),f.max(),'W',w.min(),w.median(),w.max(),sum(w>0))
print(ext('params').groupby(['block','h','rule']).capped.sum().unstack().to_string())
print('PASS')
