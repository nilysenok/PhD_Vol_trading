from pre684 import *
print(hashlib.sha256((D.parent/'deep_684/ANALIZ.md').read_bytes()).hexdigest())
t=pd.read_csv(D/'sensitivity684.csv',dtype={'block':str},float_precision='round_trip')
f=['Sflip','Vflip','Aflip']
assert len(t)==2754 and (t[f]>=0).all().all()
eq=np.testing.assert_array_equal
q=t.block.str.contains('Q')
eq(t[~q].groupby(['block','h'])[f].sum(),[[17,6,18],[17,2,19],[16,1,18],[17,2,17],[18,1,19],[11,1,13]])
a=t[(~q)&(t.h==22)]
g=a.groupby(['block','coef'])
ind=pd.MultiIndex.from_product([['2016','2018'],['Al','Au','Aa']])
eq(g[f].sum().loc[ind],[[6,0,7],[9,0,10],[1,1,1],[3,0,3],[5,0,6],[3,1,4]])
eq(g.agg({'Aabs':'median','interaction':'max','centre':'max'}).loc[ind].round(5),[[.15555,.01116,.07397],[.24629,.01122,.06864],[.06246,.00248,.01676],[.04123,.00009,.13599],[.25892,.00020,.14242],[.04977,.00013,.00988]])
r=t[q&(t.h==22)].groupby(['branch','block','coef'])[f].max().groupby(['branch','coef']).sum()
print(r)
eq(r.loc['T2019'].loc[['Al','Au']].Vflip,[6,6])
eq(r.Aflip,[12,12,12,4,4,4])
d=pd.read_csv(D/'checks684.csv')
print(d.days.min(),d.days.max(),d.days.sum(),d.den.min())
eq([d.days.min(),d.days.max(),d.days.sum(),round(d.den.min(),4)],[100,875,22542,.0972])
assert d[['common_rel','base_rel','all_rel','other_rel','S_rel','V_rel','A_rel','B_rel','direction_rel']].max().max()<9.e-15
assert d[['first_rel','second_rel']].max().max()<8.e-14
assert '4 passed' in (D.parent/'deep_684/tests_684.txt').read_text()
print('PASS')
