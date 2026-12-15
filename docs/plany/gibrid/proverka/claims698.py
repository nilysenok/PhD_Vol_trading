from review698 import *
import hashlib
print(hashlib.sha256((P/'deep_698/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
print(l[['block','rule','mae','rmse']].to_string(float_format='%.18f'))
print('VR MAE',format(l[(l.block=='2016')&(l.rule=='VR')].mae.item()*1e4,'.16f'))
co=sheet('coeff')
sel=co.query("ticker=='AFLT' and rule in ['SR','VR','AR']")
assert (sel[sel.rule.isin(['SR','VR']) & ~sel.block.eq('2015Q1')].b0>0).all()
eq(sel[~sel.block.str.contains('Q')].pivot(index=['block','h'],columns='rule',values='b0')[['SR','VR','AR']].round(6),[[.014690,.014382,.004503],[.017030,.016349,-.002149],[.038742,.036327,.001451],[.060826,.060421,.010415],[.062054,.062026,-.005160],[.105907,.103162,.005458]])
eq(u[['SR','VR','AR']].round(),[[22,21,7],[29,28,-4],[186,174,7],[119,118,21],[182,182,-15],[505,492,27]])
dec=sheet('decision')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[13,13,13],[15,15,2],[13,13,13],[13,13,13],[15,15,2],[15,15,15]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,0,0)
assert '9 passed' in (P/'deep_698/tests_698.txt').read_text()
assert sheet('ledger').n.sum()==1777932 and sheet('ledger').days.sum()*17==2002260
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1617210
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.8316,3.0244],[4.8318,3.0246],[4.8334,3.0261],[7.9516,2.6691],[7.9498,2.6659],[7.9499,2.6660],[7.9515,2.6689]])
eq((d[['within_date','cost','gain']].iloc[[0,3]]*1.e6).round(),[[189,3,186],[529,23,505]])
assert (d[['level','between_date']].abs().values<2e-6).all()
eq(a[['up','false_up']],[[1934,1373]]*3+[[2206,1550]]*3)
eq((a[['best_v','cost']]*1.e6).round().iloc[[0,3]],[[12,-341],[135,-789]])
v=u.xs(22,level='h')
for code,claim in [('U',[99,20]),('SC',[174,-1327]),('SL',[171,20]),('SE',[66,7]),('SG',[-14,-38]),('SD',[171,462])]:
 eq((v.SR-v[code]).round(),claim)
assert round((v.SR-v.J).iloc[1])==-94 and (u.SG>u.SR).all() and (u.VG>u.VR).all()
for r in 'SVA':
 e=ext('counts').query('h==22 and rule==@r+"R"',engine='python').groupby('block').different.sum()
 eq(e,[4284,4318])
print('PASS')
