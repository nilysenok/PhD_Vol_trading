from pathlib import Path
import pandas as pd,hashlib,numpy as np
doc=Path('../deep_712/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
def read(name):return pd.read_csv(name+'712.csv',dtype={'block':str},float_precision='round_trip')
s,g,n,d=map(read,['summary','gate','names','daily'])
lines=doc.decode().split('```')[1].strip().splitlines()[1:]
assert len(lines)==9
for line in lines:
 c,h,a,k,b,l,w=line.replace('−','-').replace(',','.').split()
 for y,price,m,t in zip(['2016','2018'],[a,b],[k,l],w.split('/')):
  r=s[(s.channel==c)&(s.h==int(h))&(s.block==y)].iloc[0]
  assert round(r.qp_lo,6)==float(price) and r.names==int(m)
  assert g[(g.channel==c)&(g.h==int(h))&(g.branch==r.branch)].iloc[0].wins==int(t)
assert s.loc[s.block!='2015Q1',['unknown_x','unknown_z']].sum().sum()==0
for tag in ('qp','qr','rp'):assert (s[tag+'_lo']==s[tag+'_hi']).all()
x=s[(s.channel=='S')&(s.h==22)].set_index(['branch','block'])
for y,p,reg,b in [('2016',6537,1071,'full'),('2018',3268,-21,'T2019')]:
 r=x.loc[b,y];assert (round(r.price*1e6),round(r.rp_lo*1e6))==(p,reg)
 if b=='full':assert r.qr_lo<0
for y in ('2016','2017'):
 a=[x.loc['T2019',y+'Q'+q].qp_lo for q in '234']
 print(y,a);assert a[0]<0<min(a[1:])
q=d[(d.channel=='S')&(d.h==22)&(d.block=='2016')].set_index('date').qp_lo
print(q.idxmax(),q.max(),len(q))
assert q.idxmax()=='2016-02-05' and round(q.max(),6)==.103054 and len(q)==230 and q.max()<q.sum()
y=n[(n.channel=='S')&(n.h==22)&(n.block=='2016')].set_index('ticker')
assert (y.loc[['OGKB','MGNT'],'shift']>0).all()
assert y.loc[['OGKB','MGNT'],'qp_lo'].round(6).tolist()==[.00739,-.003108]
print('PASS')
