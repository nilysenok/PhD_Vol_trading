from run769 import *
a=load(D/'personal769.csv')
for (b,h),z in a[a.block.isin(['2016','2018','2015Q2'])].groupby(['block','h']):
 z=z.drop_duplicates('ticker')
 print(b,h)
 print(z['nold measured loose n partial nz dates donors seen actions changed eligible'.split()].sum().to_dict())
 print(z[['n','low','eligible','tv','max_tv','min0','min1','mean0','mean1','personal']].agg(['min','max','mean']).to_string())
 print('weighted',np.average(z[['tv','mean0','mean1','personal']],axis=0,weights=z.actions))
print(a.query("h==22 and block in ['2016','2018']").drop(columns='sha256').to_string(index=False))
