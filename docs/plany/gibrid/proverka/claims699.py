from diagnose699 import *
import hashlib
doc=(P/'deep_699/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
eq=np.testing.assert_array_equal
f=doc.decode().split('```')
tab=np.asarray([[float(z.replace(',','.')) for z in line.split()[-5:]] for line in f[1].splitlines()[2:] if line.strip()])
eq(np.column_stack([u.SG-u.SE,u.SL-u.SE,u.SG-u.SL,u.SR-u.SE,u.SR-u.SC]).round(2),tab)
assert (u.SR>u.SE).all() and (u.SR>u.SC).all()
for code in ['SR','VR','AR']:assert (u[code]<u.SL).all() and (u[code]<u.SG).all()
x=u.xs(22,level='h')
eq((100*(x.SL-x.SE)/(x.SG-x.SE)).round(),[75,72])
eq((x.VR-x.SR).round(3),[.046,.166]);eq((x.VR-x.AR).round(2),[3.25,6.13])
b=ext('audit').query('h==22')
eq(b[b.channel=='S'][['b0','b']].round(6),[[.038742,.038732],[.105907,.105870]])
eq(b[b.channel.isin(['V','A'])].norm.round(5),[.00848,.00431,.01658,.00997])
dec=sheet('decision')
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,0,0)
assert '9 passed' in (P/'deep_699/tests_699.txt').read_text()
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
err=np.asarray([[float(z.replace(',','.')) for z in line.split()[-3:]] for line in f[3].splitlines()[2:] if line.strip()])
eq((l[['rmse','mae']]*1.e4).round(4),err[:,1:])
eq(x[['XP','SR','VR','AR']].values.ravel().round(),err[:,0])
eq((d[['within_date','cost']].iloc[[0,3]]*1.e6).round(),[[192,4],[540,23]])
eq(a[['up','false_up']].iloc[[0,3]],[[1938,1374],[2204,1547]])
eq((a[['best_v','cost']]*1.e6).round().iloc[[0,3]],[[13,-344],[139,-795]])
eq(ext('counts').query('h==22 and rule=="SR"').groupby('block').different.sum(),[4284,4318])
for year,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 delta=(mat.XP-mat.SR)*1e6
 nd=delta.loc['ticker'];mm=delta.loc['month']
 assert (delta.loc['t'][['0','1']]>0).all() and sum(mm!=0)==11
 if year=='2016':assert sum(mm>0)==11 and sum(nd>0)==13 and (nd.idxmax(),nd.idxmin())==('OGKB','PHOR')
 else:
  assert sum(mm>0)==9 and sum(nd>0)==15 and (nd.idxmax(),nd.idxmin())==('ALRS','LSRG')
  assert round(mm['2018-03'])==164 and round(mm['2018-07'])==-33
print('PASS')
