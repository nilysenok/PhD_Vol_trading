from run735 import *
from fractions import Fraction
x=pd.read_csv('profile735.csv')
assert set(x.status)=={'OK'}
x['K']=[Fraction(int(r.num),int(r.den)) for r in x.itertuples()]
x['inside']=x.num==x.den
a=x[(x.part=='all')&(x.spec=='main')].set_index('ticker')
print(a.to_string())
print('maximum',a.K.map(float).max(),a.K.map(float).idxmax())
for (spec,part),t in x[x.part.str.len()<10].groupby(['spec','part']):
 z=t.set_index('ticker')
 print(spec,part,z.n.iloc[0],'inside',z.inside.sum(),'changes',a.index[z.inside!=a.inside].tolist(),'max',z.K.map(float).idxmax(),z.K.map(float).max())
 for k in ['b','l']:print(k,'sign',a.index[np.sign(z[k])!=np.sign(a[k])].tolist(),'maxdiff',(z[k]-a[k]).abs().max(),(z[k]-a[k]).abs().idxmax())
r=x[x.part.str.len()==10].copy()
r['flip']=r.apply(lambda q:q.inside!=a.loc[q.ticker,'inside'],axis=1)
r['K']=r.K.map(float)
for k in ['b','l']:r[k+'sign']=r.apply(lambda q:np.sign(q[k])!=np.sign(a.loc[q.ticker,k]),axis=1)
print(r.groupby('ticker').agg(dict(flip='sum',bsign='sum',lsign='sum',b=['min','max'],l=['min','max'],K=['min','max'])).to_string())
print('days',r.groupby('part')[['flip','bsign','lsign']].sum().gt(0).sum())
print('peak',r.loc[r.K.idxmax()].to_dict())
print('worst',r.groupby('part').flip.sum().sort_values().tail())
print('PASS')
