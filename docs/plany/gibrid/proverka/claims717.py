from run717 import *
seal('FREEZE717.txt')
text=(P/'deep_717/ANALIZ.md').read_bytes()
print(hashlib.sha256(text).hexdigest())
x=load(D/'summary717.csv')
q=x[~x.block.str.contains('Q')].set_index(['block','h','channel'])
names=load(D/'names717.csv');days=load(D/'daily717.csv')
for line in text.decode().splitlines():
 if not line.startswith(('16  ','18  ')):continue
 y,k,*nums= line.split()
 row=q.loc['20'+y,22,k[-1]]
 vals=[(f'{z:+.6f}'.replace('-','−').replace('.',',') if z!=0 else '0') for z in row[['qp_lo','dir_lo','sym_lo','gp_lo']]]+[str(int(row.names))]
 print(y,k,vals)
 assert vals==nums
assert (q.loc[(slice(None),[1,22],'V'),'dir_lo']>0).all()
for year,h,field,value in [('2016',1,'qp_lo',.010331),('2016',1,'gp_lo',-.002991),('2018',1,'dir_lo',.007585),('2018',1,'sym_lo',-.011417),('2016',22,'price',.002496),('2018',22,'price',.000711)]:
 z=q.loc[year,h,'V'][field];print(year,h,field,z)
 assert round(float(z),6)==value
assert (q.loc['2018',5].qp_hi<0).all()
for y,h,a,n in [('2016',1,10,12),('2018',22,7,11)]:
 d=days[(days.block==y)&(days.h==h)&(days.channel=='V')]
 monthly=d.groupby(d.date.str[:7]).qp_lo.mean()
 print(y,h,(monthly>0).sum(),len(monthly))
 assert (monthly>0).sum()==a and len(monthly)==n
t=d.set_index('date').loc['2018-12-03']
print('peak',len(d),d.qp_lo.sum(),t.qp_lo,t.dir_lo)
assert len(d)==232 and d.qp_lo.sum()<t.qp_lo and round(float(t.qp_lo),6)==.048292 and round(float(t.dir_lo),6)==-.002102
assert q[q.win==1].index.tolist()==[('2018',22,'A')]
for y,exp in [('2016','PHOR'),('2018','ALRS IRAO LSRG RTKM VTBR')]:
 d=names[(names.block==y)&(names.h==22)&(names.channel=='A')&(names.qp_lo>1e-10)&(names.gp_lo>1e-10)]
 print(y,d.ticker.tolist())
 assert sorted(d.ticker)==exp.split()
gate=load(D/'gate717.csv');g=gate[(gate.h==22)&(gate.channel=='A')]
assert list(g.wins)==[0,1] and list(g.n)==[4,12] and not gate.passed.any()
assert x.pairs.sum()==205146 and x.unknown_j.sum()==886 and set(x.loc[x.unknown_j>0,'block'])=={'2015Q1'}
assert (x[x.unknown_j>0].active==0).all() and (x[x.unknown_j>0].price==0).all()
for k in ('qp','qg','gp'):assert q[k+'_lo'].equals(q[k+'_hi'])
assert 18*9*3==486 and 160942+486==161428
print('PASS')
