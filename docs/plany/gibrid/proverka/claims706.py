from review706 import *
doc=(P/'deep_706/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
tab=doc.decode().replace('−','-').replace(',','.').split('```')[1::2]
def check(values,want,prec=6):
 got=[float(format(x,f'.{prec}f')) for x in values]
 print(got,want,got==want,flush=True)
 assert got==want
for j,y in enumerate(['2016','2018']):
 L=p[p.block==y].pivot(index='h',columns='rule',values='loss')
 for k0,h in enumerate(H):
  row=tab[0].strip().splitlines()[3*j+1+k0].split()
  check(L.loc[h,['XP','NC00','NCP0','NCPM','GCPM']],list(map(float,row[-5:])),5)
 assert (L.NCPM<L.GCPM).all()
 assert (np.diff(L.loc[22,['XP','NC00','NCP0','NCPM']])*(1-2*j)>0).all()
 assert L.loc[22,'NCPD']<L.loc[22,'NCPM']
 D0=d[(d.h==22)&(d.block==y)&(d.signal=='NCPM')].iloc[0]
 val=i[(i.h==22)&(i.block==y)&(i.signal=='CPM')&(i['mode']=='N')].iloc[0]
 check(val[['raw','shift','cross','total']],list(map(float,tab[1].strip().splitlines()[j+1].split()[1:])))
 check([v[(v.h==22)&(v.block==y)].personal.mean()],[[.7912],[.8745]][j],4)
 check([D0.level,D0.sorting,D0.cost],[[-.000012,-.001746,.001046],[-.000034,.002992,.000438]][j])
 G=g[(g.h==22)&(g.block==y)].set_index(['parent','signal'])
 check(G.loc[('XP','NCPM'),['false_up','up','cost']],[[1559,2067,-.006879],[1489,2094,-.003777]][j])
 if j:
  check([G.loc[('XP','NCPM'),'best_v']],[.001319])
  check(G.loc[('NC00','NCP0'),['best_v','gain']],[.001230,.001253])
 Y=c[(c.h==22)&(c.block==y)&(c.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 gain=Y.XP-Y.NCPM
 print(gain.to_string())
 assert sum(gain['ticker']>1e-10)==[4,12][j] and len(gain['month'])==11 and sum(gain['month']>0)==[3,7][j]
 assert (gain['t']>0).sum()==2*j
 if j:check([gain['month']['2018-03']],[.001346])
 check([gain['ticker']['MTLR']],[[-.000880],[.000869]][j])
 data=p[(p.h==22)&(p.block==y)].set_index('rule').loc[['XP','NCPM']]
 check(data.mae*1e4,[[3.0262,3.0370],[2.6691,2.6675]][j],4)
 check(data.rmse*1e4,[[4.8334,4.8483],[7.9516,7.9486]][j],4)
print('PASS')
