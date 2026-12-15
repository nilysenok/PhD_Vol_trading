from run765 import *
a=load(D/'annual765.csv')
s=load(D/'support765.csv')
a=a[a.branch=='T2019']
for k in ['ticker','year']:
 t=a.groupby(k).sum(numeric_only=True)
 h=t[['days','local','complete','common','weighted','nl','ns','nw','positive','above','below']].copy()
 for name,num,den in [('C','c','local'),('D','d','local'),('L','z','local'),('S','s','common'),('W','cov','weighted'),('Cw','wc','w'),('Dw','wd','w')]:
  h[name]=t[num]/t[den]/(U if den!='w' else 1)
 print(h.to_string(float_format='%.8f'))
 print((h.C**2-h.D).max(),(h.D-h.C).max(),(h.Cw**2-h.Dw).max(),(h.Dw-h.Cw).max())
t=a.sum(numeric_only=True)
print(t)
for p in ['','a_']:
 print(p)
 for name in ['c','d','z','w','wc','wd','wz','cov','concentration']:
  print(name,t[p+name]/t.local/U)
 print('weighted',t[p+'wc']/t[p+'w'],t[p+'wd']/t[p+'w'])
for k in ['s','s12','sc','sc12','se','se12','peer']:print(k,t[k]/t.common/U)
print(s[s.active==1].groupby(['signal','h'])[['old_days','old_min','new_days','new_min','personal']].min())
