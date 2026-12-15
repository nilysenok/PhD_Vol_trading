from run664 import D,P,pd,np,sha256
print(sha256((P/'deep_664/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 x=pd.read_csv(D/(tag+'664.csv'),dtype={'block':str},float_precision='round_trip')
 return x[(x.ticker=='ALL')&x.block.isin(['2016','2018'])]
z=ext('hazard')
for j,col,vals in [(1,'p',[.3281,.3607]),(6,'p',[.0370,.0821]),(2,'b',[.1267,.1107]),(2,'conditional',[.2873,.2895]),(2,'p',[.2509,.2575]),(6,'left',[.0864,.0890])]:
 np.testing.assert_array_equal(z[(z.k==j)&(z.weight=='date')][col].round(4),vals)
s=ext('support')
np.testing.assert_array_equal(s[s.h==22].mass_hi.round(5),[.03923,.01549])
np.testing.assert_array_equal(s[['live_lo','live_hi','mass_lo','mass_hi']].iloc[0].to_numpy().round(4),[.2821,.3212,.1651,.2043])
np.testing.assert_array_equal(s[s.h==1].wait_ok_names,[15,17])
np.testing.assert_array_equal(s[s.h==5].live_ok_names,[3,14])
np.testing.assert_array_equal(s[s.h==22][['first_dates','live_dates']].values,np.zeros((2,2)))
print('PASS')
