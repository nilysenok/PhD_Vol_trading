from review689 import *
import hashlib
print(hashlib.sha256((P/'deep_689/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
eq(u[['SR','VR','AR']].round(),[[507,-4688,129],[343,-1185,-134],[93,6187,-366],[109,615,-47],[510,294,262],[529,-1528,-277]])
dec=sheet('decision')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[11,0,12],[9,1,7],[10,15,9],[10,11,9],[11,11,10],[10,8,7]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,1,0)
assert '11 passed' in (P/'deep_689/tests_689.txt').read_text()
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
vv=ext('counts').query('h==22 and rule=="VR"')
assert (vv.different==vv.observed).all()
assert (a.query('signal=="VR"').up==0).all()
assert a.query('signal!="VR"').logpart.abs().max()<1.e-6
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.8306,3.0216],[4.7609,2.8840],[4.8350,3.0221],[7.9516,2.6691],[7.9492,2.6614],[7.9492,2.6318],[7.9523,2.6677]])
eq((d[['level','within_date','between_date','cost']]*1.e6).round(),[[57,424,0,388],[8459,-429,-85,1758],[12,-296,0,81],[-26,941,30,416],[-1390,-123,281,295],[-2,-238,1,37]])
eq((ext('decomposition').query('h==1 and signal=="SR"')[['within_date','cost']]*1.e6).round(),[[653,158],[433,309]])
eq((d.query('block=="2018" and signal=="SR"')[['within','between']]*1.e6).round(),[[2547,-1576]])
eq((load(D/'decomposition688.csv').query('block in ["2016","2018"] and signal=="SR" and h==22').level*1.e6).round(),[35191,-9353])
eq(np.round([[row[s+'R']-row[r] for r in [s+'E',s+'L','K','J']] for ix,row in u.iterrows() if ix[1]==22 for s in 'SVA']),[[245,-15,-6573,503],[-76,481,-479,6598],[117,-158,-7031,45],[799,283,1466,825],[76,-49,-591,-1232],[163,-85,661,19]])
eq(np.round([row.SR-row.SC for ix,row in u.iterrows() if ix[1]==22]),[-9650,20301])
assert round(u.SG.iloc[-1]-u.SR.iloc[-1])==697
eq(a.query('signal=="SR"')[['up','false_up']],[[1892,1398],[1938,1382]])
eq((a.query('signal=="SR"')[['best_v','cost']]*1.e6).round(),[[109,-3776],[510,-4013]])
for y,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 delta=(mat.XP-mat.SR)*1e6
 m=delta.loc['month']
 eq(np.round([sum(m>0),m.max(),m.min(),delta.loc['t','1'],delta.loc['t','0'],delta.loc['ticker','AFLT']]),[5,525,-258,171,-79,-518] if y=='2016' else [9,489,-735,1509,-980,521])
 assert (m.idxmax(),m.idxmin())==(('2016-02','2016-05') if y=='2016' else ('2018-06','2018-03'))
print('all PASS')
