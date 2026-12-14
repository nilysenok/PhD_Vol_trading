"""Независимая арифметическая сверка текста о 517 по записанным результатам."""
import pandas as pd
from registered import HERE,DOC

folder=DOC/'deep_517'
article=(folder/'ANALIZ.md').read_text()
s=pd.read_csv(folder/'SUMMARY.csv').set_index(['rule','period','h'])
p=pd.read_csv(HERE/'SUMMARY_517.csv').set_index(['rule','period','h'])
rez=pd.read_csv(DOC/'krug_517/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(DOC/'krug_513/REZ.csv').set_index(['period','h','pravilo'])


def token(v,n):
    t=f'{v:.{n}f}'.replace('.',',')
    print(t,flush=True)
    assert t in article


for k in (5,22,63):
    token(rez.loc['T2019',22,'H517_P'+str(k)].m17,6)
print('P5 T2019 h22 difference to H513_P5',rez.loc['T2019',22,'H517_P5'].m17-old.loc['T2019',22,'H513_P5'].m17)
for period in ('full','full_bez2022'):
    token(rez.loc[period,22,'H517_P63'].m17,6)
key=('H517_P63','full',22)
r=s.loc[key]
assert (r.fixed,r.new)==(226,60) and r.dm<r.dm0
for v in [r.rmse-r.rmse0,r.mae-r.mae0]:
    token(v*1e4,3)
for v in [r['mean']/r.mean0,r.lrv/r.lrv0]:
    token((v-1)*100,2)
for k in ['p2','p2_hln','p_boot']:
    token(p.loc[key,k],4 if k=='p_boot' else 6)
r=s.loc['H517_P5','full',22]
token((r.rmse-r.rmse0)*1e4,3)
r=s.loc['H517_P63','T2019',22]
assert (r.fixed,r.new)==(10,11)
g=pd.read_csv(folder/'GROUPS.csv',dtype={'key':str})
g=g[(g.h==22)&(g.rule=='H517_P63')]
for (period,axis),a in g.groupby(['period','axis']):
    z=a.set_index('key').dq
    print(period,axis,int((z<0).sum()),len(z),z.idxmin(),z.idxmax())
    if period=='T2019' and axis=='shock':
        print(z)
        assert z['many']<0<z.sum()
