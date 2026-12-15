from reviewC694 import *
from hashlib import sha256
print(sha256((P/'deep_694/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
eq(u[['SR','VR','AR']].round(),[[516,541,534],[366,432,401],[94,138,114],[102,124,122],[505,646,648],[473,591,659]])
dec=sheet('decision')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[11,11,11],[10,9,9],[10,10,10],[10,9,10],[11,11,11],[10,11,11]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(1,1,0)
assert '11 passed' in (P/'deep_694/tests_694.txt').read_text()
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
vv=ext('counts').query('h==22 and rule in ["SR","VR","AR"]').groupby(['block','rule'])[['observed','different']].sum()
print(vv)
eq(vv.different,vv.observed);eq(vv.different,[4284]*3+[4318]*3)
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.8307,3.0217],[4.8306,3.0221],[4.8306,3.0219],[7.9516,2.6691],[7.9493,2.6615],[7.9491,2.6619],[7.9491,2.6616]])
eq((d[['level','within_date','between_date','cost','gain']]*1.e6).round(),[[58,432,0,397,94],[59,481,0,403,138],[59,460,0,405,114],[-27,896,30,427,473],[-26,998,28,410,591],[-26,1066,28,409,659]])
eq(a.query('signal=="AR"')[['up','false_up']],[[1876,1382],[1906,1352]])
eq((a.best_v*1.e6).round(),[107,109,111,523,524,514])
eq((a.query('signal=="AR"').cost*1.e6).round(),[-3810,-4007])
w=u.iloc[[2,5]]
eq((w.VR-w.U).round(),[51,106]);eq((w.AR-w.U).round(),[27,175])
eq((w.AR-w.AL).round(2),[-.09,.07]);assert round(w.VR.iloc[-1]-w.VL.iloc[-1],2)==-2.23
assert round(w.AE.iloc[-1]-w.AR.iloc[-1])==28 and round(w.VE.iloc[-1]-w.VR.iloc[-1])==-108
eq([round(w[c+'G'].iloc[-1]-w[c+'R'].iloc[-1]) for c in 'SVA'],[750,640,564])
for y,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 for ch in 'SVA':
  delta=(mat.XP-mat[ch+'R'])*1e6
  m=delta.loc['month'];names=delta.loc['ticker']
  assert sum(m>0)==(5 if y=='2016' else 9)
  assert delta.loc['t','1']>0>delta.loc['t','0']
  assert (names.idxmin() if y=='2016' else names.idxmax())=='AFLT'
  if ch=='A' and y=='2018':eq(np.round([m.loc['2018-06'],m.loc['2018-03'],delta.loc['t','1'],delta.loc['t','0']]),[492,-620,1540,-881])
x=ext('support').query('h==22 and part==1 and ticker=="AFLT"')[['ndates','effective','peak','rho']].copy()
x[['peak','rho']]*=100
print(x)
eq(x.round(1),[[35,8.1,31.1,8.4],[195,42.2,12.,21.9],[218,139.9,3.6,24.9],[183,62.9,5.7,12.8],[670,192.3,2.8,25.9],[722,450.2,1.1,25.3]])
print('PASS')
