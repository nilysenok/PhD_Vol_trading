from review697 import *
doc=(P/'deep_697/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
def table(j):return np.array([list(map(int,l.split()[-5:])) for l in doc.decode().replace('−','-').split('```')[j].splitlines()[2:] if l.strip()])
eq=np.testing.assert_equal
eq(last[['h','D','S','V','A']].values,table(1))
mins=q.groupby(['branch','h'],sort=False)[['D','S','V','A']].min()
print(mins*1.e6)
eq((mins*1.e6).round().reset_index()[['h','D','S','V','A']].values,table(3))
b=x[(x.h==22)&(x.branch=='T2019')]
eq(b[b.part=='Y'].S.values,[8,4,3,4]);eq(b[b.part=='P'].S.values,[8,4,2,0])
for ch in 'VA':
 z=a[(a.part=='P')&(a.year==2018)&(a.h==1)&(a.ticker!='ALL')]
 eq(z.loc[z[ch+'sign']!=0,'ticker'].values.tolist(),['AFLT','ALRS','IRAO','NVTK'])
assert (q.groupby(['branch','h']).D.max()>eps).all() and (mins.D< -eps).all()
eq(q[(q.h==22)&(q.quarter=='2015Q1')][['shift','bound']].round(6).values,[[-.000813,.000970]]*2)
k=q.loc[q['shift'].abs().idxmax()]
assert k.h==5 and k.quarter=='2018Q2' and round(abs(k['shift']),6)==.001583 and round(k.bound,6)==.004054
print('PASS')
