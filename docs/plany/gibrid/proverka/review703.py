from pre703 import *
def read_local(code):
 x=pd.read_csv(D/(code+'703.csv'),float_precision='round_trip')
 return x[((x.branch=='full')&(x.year==2016))|((x.branch=='T2019')&(x.year==2018))].copy()
a=read_local('annual')
a['rate']=a.events*100/a.usable
t=read_local('triples').groupby('year')[['n','events']].sum()
cov=read_local('coverage').groupby(['year','h']).sum(numeric_only=True)
c=read_local('contrasts')
ok=c.groupby(['h','flag','target']).passed.sum()
print(a.to_string(index=False));print(t);print(cov.to_string())
print(ok[ok==2].to_string())
print(c[c.h==22].to_string(index=False,float_format='%.9f'))
print(c[c.flag.str.lower()==c.target].to_string(index=False,float_format='%.9f'))
print('PASS')
