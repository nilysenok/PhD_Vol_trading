from audit706 import *
def ext(tag):
 x=load(D/(tag+'706.csv'));return x[~x.block.str.contains('Q')]
p=ext('ledger');g=ext('gains');d=ext('decomposition');v=ext('normalization');i=ext('interaction');c=ext('groups')
w=p.pivot(index=['branch','h'],columns='rule',values='loss')
print(w.T.to_string(float_format='%.9f'))
print((w.subtract(w.XP,axis=0)*1e6).T.to_string(float_format='%.6f'))
print(v.groupby(['block','h'])[['personal','common']].agg(['min','median','mean','max']).to_string())
print(d[d.h==22].to_string(index=False))
print(g[g.h==22].to_string(index=False))
print(i[i.h==22].to_string(index=False))
print(p[p.rule.isin(['NC00','NCP0','NCPM','XP','NI'])].to_string(index=False))
a=load(D/'freeze705.csv');b=load(D/'freeze706.csv')
pd.testing.assert_frame_equal(a,b[b.rule.isin(OLD)].reset_index(drop=True))
assert len(b)==2862 and len(a)==1458
assert len(b[(b.block=='2015Q1')&~b.rule.isin(OLD[:5])])==288
assert len(b[(b.block.str.startswith('2015'))&(b.branch=='full')])==636
print('PASS')
