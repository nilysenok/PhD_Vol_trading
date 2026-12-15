from diagnose701 import *
import hashlib
doc=(P/'deep_701/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
eq=np.testing.assert_array_equal
f=doc.decode().split('```')
def table(i,n):
 return np.array([[float(z.replace(',','.').replace('−','-')) for z in line.split()[-n:]]for line in f[i].splitlines()[2:] if line.strip()])
v=u.xs(22,level='h')
x=table(3,6)
r=np.column_stack([u.SR-u.SG,u.VR-u.VG,u.AR-u.AG,u.AR-u.AL,u.AR-u.AE,u.AR-u.AD])
print(r)
print('differences',np.round(r[:,:3],4)-x[:,:3],np.round(r[:,3:],3)-x[:,3:])
for c in 'SVA':assert (u[c+'R']<u[c+'L']).all()
assert ((u.AR>u.SR)&(u.AR>u.VR)).sum()==3
eq((v.AR-v.AC).round(4),[-.006,.0178])
dec=sheet('decision')
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,0,0)
assert '11 passed' in (P/'deep_701/tests_701.txt').read_text()
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
err=ext('ledger').query("h==22 and rule in ['AL','AR','AG']").set_index(['block','rule'])[['rmse','mae']]*1.e4
e=err.loc[[(y,k) for y in ['2016','2018'] for k in ['AL','AR']]]
print(e.to_string(float_format='%.10f'))
print('err',e.round(6).values-table(5,2))
print((err.xs('AR',level='rule')-err.xs('AG',level='rule')).abs())
eq(v.AR.round(),[187,510])
eq((d[['within_date','cost']].iloc[[2,5]]*1.e6).round(),[[191,3],[534,23]])
eq(a[['up','false_up']].iloc[[2,5]],[[1936,1375],[2202,1546]])
eq((a[['best_v','cost']]*1.e6).round().iloc[[2,5]],[[13,-342],[137,-792]])
eq(ext('counts').query('h==22 and rule=="AR"').groupby('block').different.sum(),[4284,4318])
for year,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 for par in ['XP','AL','AG']:
  delta=(mat[par]-mat.AR)*1e6
  nd=delta.loc['ticker'];mm=delta.loc['month']
  print(year,par,sum(nd>0),nd.idxmin(),sum(mm>0),mm.idxmax(),mm.max(),mm.idxmin(),mm.min(),delta.loc['t'].to_dict())
q=ext('audit').query('h==22')
norm=q.pivot(index='block',columns='rule',values='norm')[['AE','AR','AG']]
beta=ext('coeff').query('h==22 and rule=="AL"').groupby('block').b0.apply(lambda x:np.linalg.norm(x-x.mean()))
norm=np.column_stack([beta,norm])
print(norm)
eq(q[q.rule=='AR'][['low','high']].round(3),[[.793,1.149],[.762,1.132]])
eq(e.round(6),table(5,2))
assert (err.xs('AR',level='rule')-err.xs('AG',level='rule')).abs().values.max()<1e-6
eq(np.round(r[:,:3],4),x[:,:3]);eq(np.round(r[:,3:],3),x[:,3:])
eq(norm.round(6),table(1,4))
print('PASS')
