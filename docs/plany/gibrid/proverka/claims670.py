from check670 import *
print(hashlib.sha256((P/'deep_670/ANALIZ.md').read_bytes()).hexdigest())
df=csv(D/'attribution670.csv')
allrows=df[df.axis=='ALL']
print(allrows[['n','positive','changed','replace']].sum())
np.testing.assert_array_equal(allrows[['n','positive','changed','replace']].sum(),[231030,205146,190128,0])
order=pd.MultiIndex.from_product([['2016','2018'],[1,5,22],rules])
y=allrows.set_index(['block','h','rule']).loc[order]
t=y.xs(22,level=1)
np.testing.assert_array_equal((t[['KS','KV','KA','c','D']]*1.e6).round(),[[-583,-536,-117,34,254],[-179,-2731,-1817,1026,1854],[179,-580,-118,47,316],[-3413,-3434,-2665,665,3364],[-3475,-4503,-3996,1187,3179],[-554,-1821,-914,185,770]])
s=y.xs(1,level=1)
assert ((s.KS>s.c)&(s.KV>s.c)&(s.US<0)&(s.UV<0)).all()
assert (y.hi_row>y.c).all()
mn=y[['lo_all','lo_day','lo_row']].sub(y.c,axis=0)*1.e6
np.testing.assert_array_equal(mn[mn.index.get_level_values(1)>1].round(1),[[427.2,-269.8,-1241.8],[483.5,-422.9,-1836.5],[82.6,-448.1,-1261.9],[371.5,176.8,-181.0],[2033.2,965.9,-913.9],[137.6,-69.,-394.9],[3086.2,1348.2,297.7],[1978.1,488.7,-296.1],[960.3,221.7,-358.9],[6029.3,4293.6,3033.2],[6654.3,3924.4,2284.8],[1324.2,775.,309.1]])
x=df[df.h==22]
for axis,expected in [('ticker',[5,6,3,12,12,10]),('month',[4,6,6,6,4,3])]:
 z=x[x.axis==axis]
 np.testing.assert_array_equal((z.lo_row-z.c>1.e-10).groupby([z.block,z.rule]).sum().loc[t.index],expected)
vr=x[x.rule=='VR'];r=vr[vr.axis=='t'].sort_values(['block','key'])
print(r[['block','key','D','lo_row','c']])
np.testing.assert_array_equal((r.D*1.e6).round(),[320,1533,1829,1350])
np.testing.assert_array_equal(r.lo_row>r.c,[False,False,True,True])
for year,g in vr[vr.axis=='ticker'].groupby('block'):
 print(year,g.key[g.D.idxmax()],g.key[g.D.idxmin()])
print('PASS')
