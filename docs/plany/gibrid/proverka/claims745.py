from pre745 import *
L,G,A=[load(D/f'{x}745.csv') for x in ('ledger','groups','params')]
for (year,h,b),x in L[~L.block.str.contains('Q')].groupby(['block','h','base']):
 z=x.set_index('rule')
 print(year,h,b,'gain vs C end and both micro')
 for f in ['end','both']:print(((z.at['C',f]-z.loc[['Gi','Mi','Fi'],f])*1e6).to_list())
 if h!=22:continue
 a=A[(A.block==year)&(A.h==h)&(A.base==b)]
 for _,r in a.iterrows(): print(r.signal,r.dates,r.energy,min(r.iloc[-17:]),max(r.iloc[-17:]))
 print('cost, equal cost',z.loc[['C','Mi'],['cost','equal_cost']].values*1e6,'flips',z.loc['Mi',['flipC_end','flipC_both']].tolist(),'clipped',x.clipped.sum())
 u=G[(G.block==year)&(G.h==h)&(G.base==b)&(G.axis=='month')].pivot(index='key',columns='rule',values='end')
 print('months',(u.C-u.Mi>1e-12).sum())
