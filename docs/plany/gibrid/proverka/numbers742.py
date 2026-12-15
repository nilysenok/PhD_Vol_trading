from run742 import load,D
x=load(D/'moments742.csv')
t=x[x.block.isin(['2016','2018'])]
c=t[(t.h==22)&(t.axis=='all')]
print(c[['block','base','signal','n','lo','hi','discord','covA','covC','covP','covL','flag','flipA','flipC','flipP','flipL']].to_string(index=False,float_format=lambda x:f'{x:.10f}'))
for (b,base,r,a),q in t[(t.h==22)&(t.axis!='all')].groupby(['block','base','signal','axis']):
 print(b,base,r,a,q.flag.sum(),q.loc[q.flag==1,'key'].tolist())
print(x.loc[(x.h==22)&(x.axis=='all')&(x.signal=='W')&(x.base=='R')&(x.branch=='full')][['block','n','days','daysP','discord']])
