from core666 import *
g=pd.read_csv(D/'coverage666.csv',float_precision='round_trip')
m=pd.read_csv(D/'personal665.csv')
cur=m[(m.signal=='S')&(m.rule=='R')]
combined=g[(g.scope=='Q')&(g.ticker!='ALL')].merge(cur,on=['branch','block','h','ticker'],validate='one_to_one')
assert len(combined)==16*17*3 and (combined.C==combined.current).all()
for h in (1,5,22):
 x=g[(g.scope=='Q')&(g.branch=='full')&(g.block=='2015Q1')&(g.h==h)]
 i=x[x.ticker!='ALL'];a=x[x.ticker=='ALL'].iloc[0]
 print(h,a.to_dict(),'min',i.S.min(),i.loc[i.S==i.S.min(),'ticker'].values)
 assert i.S.min()>=2 and a.S_days>=22
for b in ['2015Q4','2017Q4']:
 x=g[(g.scope=='YTD')&(g.branch=='T2019')&(g.block==b)&(g.ticker=='ALL')]
 print(x.to_string(index=False))
assert (g.diff_sum==0).all()
print('PASS')
