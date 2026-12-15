from run736 import *
m=load(D/'menus736.csv');s=load(D/'summary736.csv');x=load(D/'slopes736.csv');z=load(D/'signals736.csv')
print(m.to_string(index=False))
print(z.groupby('branch').Z.agg(['size','count','min','max']))
print(s.groupby(['branch','h'])[['n','shifted']].agg(['min','max','sum']))
print(s.groupby(['branch','h'])[['nonzero','plus','winA']].count())
print(s[s.block.str.contains('Q')].groupby(['branch','h'])[['passedA','passedE']].sum())
print(s[~s.block.str.contains('Q')].to_string(index=False,float_format=lambda x:f'{x:.10f}'))
print(s[s.nonzero!=11].to_string(index=False))
print(x.groupby(['branch','block','h']).ntrain.agg(['min','max']).to_string())
external=x[~x.block.str.contains('Q')].copy()
for c in ['personal','average','wrong']:
 external[c+'err']=abs(external[c]-external.actual)
for k,t in external.groupby(['block','h']):
 print(k,'positive E',t[t.normE>0].ticker.tolist())
 for col in ['normG','normE','width','actual','personalerr','averageerr','wrongerr']:
  p=t.loc[abs(t[col]).idxmax()]
  print(col,p.ticker,p[col])
 for c in ['averageerr','wrongerr']:
  q=t[c]-t.personalerr
  r=q.abs().idxmax()
  print(c,t.loc[r].ticker,q.loc[r],q.sum(),q.sum()-q.loc[r])
print('PASS')
