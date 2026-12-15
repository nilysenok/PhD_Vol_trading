from extra683 import *
import hashlib
print(hashlib.sha256((P/'deep_683/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
eq(u.round(),[[310,408,191,595,554,-97],[17,299,139,-88,-1019,-282],[-159,-252,151,-64,1119,93],[2460,4475,4035,4147,3594,-2015],[102,1382,1124,1036,644,-1281],[-45,11,16,2,-21,-56]])
eq(c[['SR','VR','AR']].round(),[[18,89,194],[61,303,727],[7,1,1644],[823,892,1658],[357,408,497],[6,2,30]])
a=ext('graph').query('h==22')
coef=np.vstack([sub[['Sp','Vu','Al','Au','Aa']].agg(['min','median','max']).T.values for _,sub in a.groupby('block')])
eq(coef.round(5),[[-.17248,.08921,.25944],[-4.58970,-.12473,.80668],[-.83095,-.04289,.69351],[-1.49399,.11915,.73406],[-.19312,.13003,.67817],[-.30844,-.00568,.22942],[-4.10961,.06870,1.01117],[-.32526,-.05981,.12614],[-1.94271,-.03291,.48102],[-.22212,.07628,.71003]])
dec=load(D/'decision683.csv')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[10,14,11],[9,6,6],[13,2,13],[9,10,8],[10,8,8],[12,12,6]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(1,2,0)
assert '12 passed' in (P/'deep_683/tests_683.txt').read_text()
print('all PASS')
