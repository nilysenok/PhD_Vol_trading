import pandas as pd
a=pd.read_csv('detail815.csv')
for k in 'UPM':
 a[k+'effective']=a[k+'plus']+a[k+'minus']
 a[k+'stable']=a[k+'stableP']+a[k+'stableM']
 a[k+'pass']=(a[k+'plus']>0)&(a[k+'minus']>0)&(a.common+(a.single if k!='M' else 0)>=22)
print(a[~a.Ppass][['branch','block','h','ticker','common','Pplus','Pminus']].to_string(index=False))
print(a.groupby('h').sum(numeric_only=True).T)
for (b,h),z in a[a.block.str.len()==4].groupby(['block','h']):
 s=z.sum(numeric_only=True)
 print(b,h,s.to_dict())
 for k in 'UPM':print(k,'stable %',100*s[k+'stable']/s[k+'effective'])
 print('reachable %',100*s.reachable/s.days,'above %',100*s.above/s.days)
