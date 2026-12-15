from score648 import *
assert all('OK' in s for s in subprocess.check_output(['shasum','-a','256','-c','FREEZE648.txt'],cwd=D).decode().splitlines())
g=load(D/'graph648.csv');grp=['branch','block','h','signal']
assert len(g)==44064 and (g.active==16).all()
for j in ['0','1']:np.testing.assert_allclose(g['R'+j]*16,g['r'+j],rtol=1.e-13,atol=1.e-16)
print(g[~g.block.str.contains('Q')].groupby(grp).agg(dict(n='min',other='min',positive='min',overlap='min',active='min')))
un=g.drop_duplicates(['block','h','signal','left','right'])
assert len(un)==34272
print('all ordered',len(g),'unique',len(un),'symmetric unordered',len(g)//2,len(un)//2)
def square(f,p):
 return (f[p+'0']**2+f[p+'1']**2).sum()
for key,sub in g[~g.block.str.contains('Q')&(g.h==22)].groupby(grp):
 ratio=lambda p:np.sqrt(square(sub,p)/square(sub,'R'))
 nr=lambda p:np.sqrt(sum(((sub['R'+j]-sub[p+j])**2).sum() for j in ['0','1'])/square(sub,'R'))
 cs=lambda p:sum((sub['R'+j]*sub[p+j]).sum() for j in ['0','1'])/np.sqrt(square(sub,p)*square(sub,'R'))
 print(key,'E/R',ratio('E'),'L/R',ratio('L'),'(R-E)/R',nr('E'),'(R-L)/R',nr('L'),'cosRE',cs('E'),'cosRL',cs('L'))
print('PASS')
