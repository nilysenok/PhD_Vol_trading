from extra685 import *
import hashlib
eq=np.testing.assert_array_equal
eq(u.round(),[[515,554,369,498,422,490,463,525],[-361,-1019,276,-838,-595,-73,-89,-637],[1484,1119,-56,1323,1262,1085,921,1201],[4320,3594,4478,3652,3624,4365,4296,3622],[1044,644,1205,673,680,967,1013,589],[-19,-21,16,11,-44,-202,-18,4]])
eq(c[['SR','VR','AR']].round(),[[104,95,165],[407,342,661],[99,80,807],[1427,1410,1609],[466,458,468],[218,137,1]])
a=ext('graph').query('h==22')
eq(a.groupby('block')[['Szero','Vzero','Azero','ready']].sum(),[[18,1871,1042,4284],[13,1011,61,4318]])
dec=load(D/'decision685.csv')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[11,11,11],[10,9,9],[13,13,12],[8,8,8],[8,8,7],[11,10,6]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,0,0)
assert '13 passed' in (P/'deep_685/tests_685.txt').read_text()
print(hashlib.sha256((P/'deep_685/ANALIZ.md').read_bytes()).hexdigest())
print('all PASS')
