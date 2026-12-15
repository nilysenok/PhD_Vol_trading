from run780 import *
seal('FREEZE780.txt')
t=load('moment780.csv')
c=load('clock780.csv')
print(c.drop(columns='sha256').to_string(index=False))
for row in t.itertuples():
 if 'Q' in row.block:continue
 a,b,d=[int(x)/row.old/N for x in [row.old0,row.old2,row.old3]]
 x,y,z,q=[int(v)/row.C/N for v in [row.c0,row.c1,row.c2,row.c3]]
 print(row.block,row.h,row.channel,'old',row.old,'%.9f %.9f %.9f'%(a,b,d),'B %.9f'%(int(row.b1)/row.B/N),'C %.9f %.9f %.9f %.9f'%(x,y,z,q),'drop %.9f %.9f'%(b-d,y-z),row.shape,row.support,row.passed,row.common)
print(t.groupby(['h','channel'])[['shape','support','passed','common']].sum())
