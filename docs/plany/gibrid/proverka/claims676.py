from score676 import *
print(hashlib.sha256((P/'deep_676/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'676.csv'))
 if tag=='ledger':assert t.n.sum()==1572786
 return t[~t.block.str.contains('Q')]
x=ext('ledger');z=x.pivot(index=['block','h'],columns='rule',values='loss')
u=z[['SR','VR','AR']].rsub(z.XP,axis=0)*1e6
u['AU']=1e6*(z.AU-z.AR)
print(u)
eq=np.testing.assert_array_equal
eq(u.round(),[[-48,25,-54,-52],[-105,-278,-1,13],[-1079,-1955,-192,414],[1513,1894,5489,851],[6451,8110,11383,656],[-3402,-5912,10961,1382]])
assert (z.SU<z.SR).all() and (z.VU<z.VR).sum()==5 and round((z.VU-z.VR).iloc[0]*1e6)==19
eq(z.loc[('2018',22),['AR','XP']].round(6),[.414961,.425923])
p=ext('params')
q=p[p.rule.isin(['SR','VR','AR'])&(p.h==22)].groupby(['block','rule']).agg(dict(theta='mean',ready='sum',capped='sum',changed='sum'))
print(q.to_string(float_format='%.10f'))
eq(q.xs('AR',level='rule').theta.round(6),[-.016066,.044315])
eq(q.xs('AR',level='rule').capped,[0,217])
assert q.loc[('2018','VR'),'capped']==374
l=x[(x.h==22)&x.rule.isin(['XP','SR','VR','AR'])]
print((l[['rmse','mae']]*1.e4).to_string(float_format='%.10f'))
eq((l[['rmse','mae']]*1.e4).values.reshape(2,4,2).transpose(0,2,1).reshape(4,4).round(4),[[4.8334,4.8444,4.8532,4.8325],[3.0262,3.0354,3.0425,3.0231],[7.9516,7.9419,7.9474,7.9198],[2.6691,2.5893,2.5995,2.5751]])
e=ext('decomposition').query('h==22')
r=1.e6*e[['level','sorting','cost','within_date','between_date']]
print(r.to_string())
eq(r[e.signal=='AR'].round(),[[378,-546,24,71,-618],[-2402,21012,7648,-68,21079]])
eq(r.iloc[3:5,1:3].round(),[[6123,7758],[9840,13219]])
g=ext('gains').query("h==22 and signal=='AR' and parent=='XP'")
eq(g[['up','false_up']],[[544,465],[2775,1940]])
eq((g[['cost','best_v']]*1e6).round(),[[-663,13],[-2379,1142]])
for y,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 d=(mat.XP-mat.AR)*1e6
 n=d.loc['ticker'];m=d.loc['month']
 eq([sum(n>0),sum(m>0),n.idxmax(),n.idxmin()], [8,7,'PHOR','RTKM'] if y=='2016' else [16,6,'MTSS','MOEX'])
 eq(d.loc['t'].round(),[0,-210,18] if y=='2016' else [0,7761,3200])
 if y=='2016':assert round(m['2016-07'])==-492
 else:eq(m.loc[['2018-04','2018-03']].round(),[8040,-1695])
assert '11 passed' in (P/'deep_676/tests_676.txt').read_text()
assert '127 732' in (P/'deep_675/ANALIZ.md').read_text() and 127732+1242==128974
print('PASS')
