from score685 import *
def ext(tag):
 r=load(D/(tag+'685.csv'));return r[~r.block.str.contains('Q')]
p=ext('ledger').pivot(index=['block','h'],columns='rule',values='loss')
u=p[['SE','SC','SG','AE','AG','SR','VR','AR']].rsub(p.XP,axis=0)*1.e6
c=ext('decomposition').pivot(index=['block','h'],columns='signal',values='cost')*1.e6
print(u.to_string(float_format='%.8f'))
print(c.to_string(float_format='%.8f'))
for b,q in ext('graph').query('h==22').groupby('block'):
 print(b,q[['Szero','Vzero','Azero','ready']].sum())
 for code in ('S','V','A'):
  den=51 if code=='S' else q.ready.sum()
  print(code,q[code+'zero'].sum()/den)
  if code!='S':
   for col in ['before','after']:
    print(col,np.average(q[code+col],weights=q.ready),q[code+col].mean())
print(ext('params').groupby(['block','h','rule']).capped.sum().unstack().to_string())
print('PASS')
