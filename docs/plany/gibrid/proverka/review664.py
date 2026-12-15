from run664 import D,pd,np
def read(tag):
 a=pd.read_csv(D/(tag+'664.csv'),dtype={'block':str},float_precision='round_trip')
 return a[a.ticker=='ALL'] if 'ticker' in a and tag!='episodes' else a
for y in ('2016','2018'):
 def ext(tag):
  a=read(tag);return a[a.block==y]
 print(y)
 e=ext('episodes')
 print(ext('counts').to_string(index=False))
 print(ext('support').to_string(index=False))
 r=ext('risks')
 print(r[r.n>0].groupby('state').k.max())
 print(r[(r.state=='W')&(r.n>0)].to_string(index=False))
 hz=ext('hazard');print(hz[hz.p.notna()].to_string(index=False))
 print('start and observed D',sum(e.L>0),e.L.max(),e.D.max(),e.a.max())
 print('gap',e[e.status=='gap'].groupby('last').size())
 print('right',e[e.status=='right'].groupby('last').size())
 print('replace',sum(e.status=='replace'))
 print('known',sum(~e.status.isin(['gap','right'])))
 for j in [2,6,23]:
  started=e.L==j;occupied=(e.L>0)&(e.L<=j)&(e.L+e.D>j)
  print(j,started.sum(),occupied.sum(),e[started].origin.nunique(),e[occupied].origin.nunique())
print('PASS')
