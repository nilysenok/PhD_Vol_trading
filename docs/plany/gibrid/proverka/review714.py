from run714 import *
seal('FREEZE714.txt')
a=load(D/'annual714.csv')
r=load(D/'rows714.csv')
p=load(D/'support714.csv')
g=load(D/'gate714.csv')
q=load(D/'decisions714.csv')
print(a[a.branch=='T2019'].groupby('year')[['requests','donors','full','changes','distance','overlap','total']].sum().to_string())
print(a.groupby('year').peak.max())
print(g.groupby(['branch']).wins.value_counts())
print(q.groupby(['channel','h'])[['cross_passes','gap_passes']].min())
allgroups=[]
for (br,kind,blk,h,ch),arr in r.groupby(['branch','kind','block','h','channel']):
 assert len(arr)==17
 if min(arr.n)==0:continue
 out=dict(branch=br,kind=kind,block=blk,h=h,channel=ch)
 for col in ['c11','c12','c21','c22','g11','g12','g21','g22','diag','cross','gap']:
  out[col]=fsum(arr[col])/17
 for col in ['gap','cross']:
  out[col+'pos']=(arr['sign_'+col]>0).sum()
  names=arr.set_index('ticker')[col]
  out[col+'min']=names.min();out[col+'max']=names.max();out[col+'left']=names.idxmin();out[col+'right']=names.idxmax()
 for col in ['pairs','n11','n22','n','dx','dz','both']:out[col]=arr[col].sum()
 allgroups.append(out)
summary=pd.DataFrame(allgroups)
summary.to_csv(D/'review714.csv',index=False,mode='x')
print(summary[(summary.kind=='year')&(summary.h==22)&(summary.branch=='T2019')].to_string(index=False,float_format='%.7f'))
print('PASS')
