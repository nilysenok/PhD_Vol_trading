from review693 import *
from fractions import Fraction
eq=np.testing.assert_array_equal
eq(u[['SR','VR','AR']].round(),[[160,505,504],[-381,341,341],[-850,87,77],[-3,103,102],[-490,497,494],[-548,485,490]])
dec=sheet('decision')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[8,11,11],[7,9,9],[9,10,10],[10,10,10],[9,11,11],[9,10,10]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,0,0)
assert '12 passed' in (P/'deep_693/tests_693.txt').read_text()
assert abs(float(Fraction(1,17)-(Fraction(1,81)+Fraction(9,89))/2)-.0020888921527828716)<1e-16
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.8340,3.0168],[4.8307,3.0216],[4.8307,3.0217],[7.9516,2.6691],[7.9494,2.6557],[7.9493,2.6615],[7.9493,2.6615]])
eq((d[['level','within_date','between_date','cost','gain']]*1.e6).round(),[[80,-378,-2,550,-850],[58,425,0,396,87],[57,411,0,391,77],[-40,91,32,631,-548],[-27,908,30,427,485],[-27,908,30,421,490]])
eq(a[['up','false_up']],[[1912,1396],[1881,1389],[1894,1400],[1760,1230],[1949,1388],[1955,1392]])
eq((a[['best_v','cost']]*1.e6).round(),[[149,-4469],[108,-3800],[108,-3789],[374,-4919],[522,-4093],[517,-4057]])
for ch in 'SVA':
 v=u[ch+'R']
 print('controls',ch,pd.DataFrame({r:v-u[r] for r in [ch+k for k in 'LEGDC']+list('UKJ')}).to_string())
 print('names',ch)
 for y,t in ext('groups').query('h==22').groupby('block'):
  mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
  delta=(mat.XP-mat[ch+'R'])*1e6
  m=delta.loc['month'];names=delta.loc['ticker']
  print(y,sum(m>0),names.idxmax(),names.idxmin(),delta.loc['t'].to_dict())
print('PASS')
