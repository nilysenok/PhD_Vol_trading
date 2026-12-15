from review692 import *
from hashlib import sha256
print(sha256((P/'deep_692/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
eq(u[['SR','VR','AR']].round(),[[3804,3735,3690],[4407,3470,3603],[5321,5589,5624],[-14617,-14658,-13359],[-26308,-23220,-23215],[-22310,-22045,-22188]])
dec=sheet('decision')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[10]*3,[14]*3,[14]*3,[1]*3,[1]*3,[2]*3])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,1,0)
assert '7 passed' in (P/'deep_692/tests_692.txt').read_text()
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.6512,2.5782],[4.6518,2.5794],[4.6518,2.5803],[7.9516,2.6691],[7.9568,2.4812],[7.9567,2.4818],[7.9567,2.4821]])
eq((d[['level','within_date','between_date','cost','gain']]*1.e6).round(),[[38985,240,-1128,32776,5321],[38767,229,-1406,32002,5589],[38685,240,-1437,31864,5624],[-9382,-265,-1813,10850,-22310],[-9347,-352,-1631,10715,-22045],[-9378,-256,-1743,10811,-22188]])
eq(d.query('signal=="SR"').mean_b.round(3),[.268,.149])
eq((ext('decomposition').query('h==1 and signal=="SR" and block=="2018"')[['within_date','between_date']]*1.e6).round(),[[1049,-4440]])
v=u.iloc[[0,3]];w=u.iloc[[2,5]]
eq((v.SR-v.U).round(),[71,31]);eq((v.SL-v.SR).round(),[123,1285])
eq((w.VR-w.U).round(2),[.56,4.67]);eq((w.VR-w.VL).round(2),[4.72,-41.82])
eq((w.AR-w.AL).round(2),[.07,463.44]);assert w.AR.iloc[-1]<w.U.iloc[-1]
for ch in 'SVA':
 eq(np.sign(w[ch+'R']-w[ch+'E']),[1,-1])
 assert (w.K>w[ch+'R']).all() and (w[ch+'D']>w[ch+'R']).all()
eq(a.query('signal=="SR"')[['up','false_up']],[[14,11],[6,6]])
assert round(1.e6*a.query('signal=="SR"').cost.iloc[-1],2)==-19.19
for y,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 for ch in 'SVA':
  assert sum((mat.XP-mat[ch+'R']).loc['month']>0)==(7 if y=='2016' else 5)
 delta=(mat.XP-mat.SR)*1e6
 m=delta.loc['month'];names=delta.loc['ticker']
 eq(np.round([m.max(),m.min(),delta.loc['t','1'],delta.loc['t','0']]),[9003,-10659,5945,-624] if y=='2016' else [4755,-23751,-5543,-16766])
 assert (m.idxmax(),m.idxmin(),names.idxmax(),names.idxmin())==(('2016-07','2016-10','VTBR','MTLR') if y=='2016' else ('2018-04','2018-03','MOEX','SBER'))
print('all PASS')
