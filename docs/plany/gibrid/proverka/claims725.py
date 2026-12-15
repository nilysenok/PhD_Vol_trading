from pre725 import *
frozen('FREEZE725.txt');frozen('FREEZEDATES725.txt')
def ext(x):return x[~x.block.str.contains('Q')]
def tab(name):return load(D/(name+'725.csv'))
r=tab('ledger')
print(ext(r).pivot(index=['block','h'],columns='rule',values='loss')[['XP','S','V','A','N','SD','C','PX']].to_string())
print(ext(r)[ext(r).h==22].pivot(index=['block'],columns='rule',values=['mae','rmse']).loc[:,(slice(None),['XP','S','V','A'])].to_string())
a=tab('gains')
print(a[(a.h==22)&a.block.str.contains('Q')].groupby(['branch','signal','parent']).gain.agg(lambda x:(x>1e-10).sum()))
print(ext(a[(a.h==22)&(a.signal=='S')&(a.parent=='XP')]).to_string())
p=ext(tab('params'))
print(p.groupby('block')[['n','N','S']].sum())
print(p.groupby('block')[['m','freq']].mean())
print(ext(tab('decomposition').query('h==22')).to_string())
for (b,axis),x in tab('groups').query('h==22 and n>0').groupby(['block','axis']):
 d=x.pivot(index='key',columns='rule',values='dq')
 gain=d.XP-d.S
 print(b,axis,(gain>0).sum(),len(gain),gain.idxmin(),gain.min(),gain.max())
z=ext(tab('dates_ext')).reset_index(drop=True)
print(z[z.h==22].to_string())
a=load(P/'deep_725/dates.csv')
print((z[['contribution','without']]-a[['contribution','without']]).abs().max())
pd.testing.assert_frame_equal(z,a,check_dtype=False,atol=1.e-9,rtol=1.e-9)
print('PASS')
