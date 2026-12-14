"""Проверка численных тезисов разбора по уже подтверждённым таблицам."""
import pandas as pd
from registered import HERE,DOC

folder=DOC/'deep_515'
s=pd.read_csv(folder/'SUMMARY.csv').set_index(['rule','period','h'])
p=pd.read_csv(HERE/'SUMMARY_515.csv').set_index(['rule','period','h'])
cal=pd.read_csv(HERE/'calibration.csv')
cal=cal[cal.h==22].set_index(['branch','k'])
for branch in ['full','T2019']:
    r=cal.loc[branch,22]
    print(branch,'calibration pp',(r.prob-r.rate)*100,'sensitivity',r.sensitivity)
    assert (r.brier<cal.loc[branch,5].brier)==(branch=='full')

key=('H515_P22','full',22)
r=s.loc[key]
assert (r.fixed,r.new)==(211,70) and r.dm<r.dm0
print('RMSE/MAE increments ×10000',1e4*(r.rmse-r.rmse0),1e4*(r.mae-r.mae0))
print('DM mean and LRV increments in %',100*(r['mean']/r.mean0-1),100*(r.lrv/r.lrv0-1))
print('p2 HLN bootstrap',p.loc[key,['p2','p2_hln','p_boot']].to_list())
r=s.loc['H515_P22','T2019',22]
assert (r.fixed,r.new)==(6,13)
g=pd.read_csv(folder/'GROUPS.csv',dtype={'key':str})
g=g[(g.h==22)&(g.rule=='H515_P22')]
for (period,axis),a in g.groupby(['period','axis']):
    z=a.set_index('key').dq
    print(period,axis,int((z<0).sum()),len(z),z.idxmin(),z.idxmax())
    if period=='T2019' and axis=='shock':
        assert z.gt(0).all()
