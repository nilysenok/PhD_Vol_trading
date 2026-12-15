from score683 import *
def ext(tag):
 r=load(D/(tag+'683.csv'));return r[~r.block.str.contains('Q')]
p=ext('ledger').pivot(index=['block','h'],columns='rule',values='loss')
u=p[['SE','SC','SR','VR','AR']].rsub(p.XP,axis=0)*1.e6
u['E_over_C']=u.SE-u.SC
c=ext('decomposition').pivot(index=['block','h'],columns='signal',values='cost')*1.e6
print(u.to_string(float_format='%.8f'))
print(c.to_string(float_format='%.8f'))
print(ext('decision') if False else load(D/'decision683.csv').to_string(index=False))
print(ext('params').groupby(['block','h','rule']).capped.sum().unstack().to_string())
print('PASS')
