from audit709 import *
def ext(tag):
 x=load(D/(tag+'709.csv'));return x[~x.block.str.contains('Q')]
p=ext('ledger');g=ext('gains');d=ext('decomposition');v=ext('params');c=ext('groups')
w=p.pivot(index=['branch','h'],columns='rule',values='loss')
print(w.T.to_string(float_format='%.9f'))
print((w.subtract(w.XP,axis=0)*1e6).T.to_string(float_format='%.6f'))
print(v[v.h==22].to_string(index=False))
print(d[d.h==22].to_string(index=False))
print(g[(g.h==22)&(g.parent=='XP')].to_string(index=False))
print(p[p.rule.isin(['SR','VR','AR','XP'])].to_string(index=False))
b=load(D/'freeze709.csv')
assert len(b)==1242 and len(b[(b.block=='2015Q1')&~b.rule.isin(RULES[:5])])==108
assert len(b[(b.block.str.startswith('2015'))&(b.branch=='full')])==276
f=b.pivot(index=['branch','block','h'],columns='rule',values='sha256')
assert f.SC.equals(f.AE)
print('PASS')
