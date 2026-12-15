from audit695 import *
keys=['branch','block','ticker','h']
new=load(D/'coeff695.csv')
old=load(D/'coeff693.csv')
for a,b in OLD.items():
 x=new[new.rule==a].set_index(keys).sort_index()
 y=old[old.rule==b].set_index(keys).sort_index()
 cols=['b0','bx','bz','bu','t0','tx','tz','tu']
 assert x.index.equals(y.index)
 print(a,sha(x[cols]),b,sha(y[cols]))
 assert sha(x[cols])==sha(y[cols])
clock=load(D/'window695.csv')
for key,t in clock.groupby(['branch','block']):
 r=t[t.h==1]
 assert set(r.k)==set(range(1+min(len(r)-23,22)))
 assert len(r[r.k>0])==len(r)-23
 assert (r.mature.dropna()<r.t[r.mature.notna()]).all()
 print(key,len(r),len(r[r.k>0]),len(r[r.k==22]))
print(clock.query('block in ["2016","2018"] and k>0').groupby(['block','h'])[['M','q','AV','VS']].agg(['min','max','mean']).to_string())
print('PASS')
