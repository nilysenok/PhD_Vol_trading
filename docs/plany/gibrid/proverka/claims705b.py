from review705 import *
doc=(P/'deep_705/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
tab=doc.decode().replace('−','-').replace(',','.').split('```')[1::2]
X=ext('groups')
def check(values,want,prec=6):
 got=[float(format(x,f'.{prec}f')) for x in values]
 print(got,want,flush=True)
 assert got==want
for j,y in enumerate(['2016','2018']):
 L=p[p.block==y].pivot(index='h',columns='rule',values='loss')
 for k,h in enumerate(H):
  row=tab[0].strip().splitlines()[3*j+1+k].split()
  check(L.loc[h,['XP','000','C00','CP0','CPM']],list(map(float,row[-5:])),5)
 assert ((L['000']<L.XP)==(j==0)).all()
 assert (np.diff(L.loc[22,['000','C00','CP0','CPM']])*(1-2*j)>0).all()
 assert L.loc[22,'CPD']<L.loc[22,'CPM']<min(L.loc[22,'CMP'],L.loc[22,'JJJ'])
 D0=d[(d.h==22)&(d.block==y)&(d.signal=='CPM')].iloc[0]
 check([D0.level,D0.sorting,D0.cost,D0.gain],list(map(float,tab[1].strip().splitlines()[j+1].split()[1:])))
 G=g[(g.h==22)&(g.block==y)].set_index(['parent','signal'])
 assert G.loc[('XP','CPM'),'up']==[8,21][j]
 if j:
  check([D0.within,D0['between']],[.003136,-.000923])
  check(G.loc[('C00','CP0'),['best_v','gain']],[.001437,.001446])
  check(G.loc[('CP0','CPM'),['best_v','gain','cost']],[.000140,.000918,-.001842])
  assert list(G.loc[('CP0','CPM'),['false_up','up']])==[1247,1981]
  check(G.loc[('XP','CPM'),['logpart','linear']],[.135060,-.153056])
 mass=m[(m.h==22)&(m.block==y)].groupby('j')[['peak','effective']].median()
 check(mass.effective,[[163.4,74.8,19.5],[591.9,252.5,48.4]][j],1)
 check([mass.peak[2]*100],[[19.0],[8.2]][j],1)
 Y=X[(X.h==22)&(X.block==y)&(X.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 gain=Y.XP-Y.CPM
 print(gain.to_string())
 assert sum(gain['ticker']>1e-10)==[12,4][j] and len(gain['month'])==11 and sum(gain['month']>0)==[7,5][j]
 assert y+'-12' not in gain['month']
 assert (gain['t']>0).sum()==1-j
 if j:check([gain['month']['2018-03']],[-.021203])
 check([gain['ticker'][['MTLR','SBER'][j]]],[[-.006835],[-.004716]][j])
 data=p[(p.h==22)&(p.block==y)].set_index('rule').loc[['XP','CPM']]
 check(data.mae*1e4,[[3.0262,2.5618],[2.6691,2.4832]][j],4)
 check(data.rmse*1e4,[[4.8334,4.6530],[7.9516,7.9518]][j],4)
print('PASS')
