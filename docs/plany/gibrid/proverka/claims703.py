from review703 import *
doc=(P/'deep_703/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
tables=doc.decode().replace('−','-').replace(',','.').split('```')[1::2]
for j,r in enumerate(a.itertuples()):
 y,h=r.year,r.h
 head=([str(y)] if h==1 else [])+[str(h)]
 assert tables[0].strip().splitlines()[j+1].split()==head+[str(r.usable),str(r.events),str(r.dates),f'{r.rate:.2f}%']
 x=c[(c.year==y)&(c.h==h)&(c.flag.str.lower()==c.target)].set_index('flag')
 assert x.loc['C','names2']==17
 values=[f"{x.loc['C','delta']:+.4f}",f"{x.loc['P','delta']*100:+.3f}",f"{x.loc['M','delta']:+.3f}",str(x.loc['M','names2'])]
 print(head,values)
 assert tables[1].strip().splitlines()[j+1].split()==head+values
assert (cov.pairs==cov.usable).all()
f=pd.read_csv(D/'coverage703.csv')
f=f[f.year==2015].groupby(['branch','h'])[['pairs','usable']].sum()
assert (f.pairs-f.usable).eq(610).all()
assert t.values.tolist()==[[3910,86],[3944,120]]
assert cov.loc[(2018,22),BANDS[:4]].tolist()==[1517,210,231,2360]
assert c[(c.passed==1)&(c.target=='m')][['year','h','flag','names2']].values.tolist()==[[2018,22,'P',9]]
assert c[(c.flag=='P')&(c.target=='p')&(c.h==22)][['e0','e1']].values.tolist()==[[22,32],[28,31]]
assert c[(c.flag=='M')&(c.target=='m')&(c.h==22)][['cells','cells2']].values.tolist()==[[8,3],[8,4]]
print('PASS')
