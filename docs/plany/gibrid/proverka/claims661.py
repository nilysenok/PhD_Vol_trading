from score661 import *
import hashlib
if (P/'deep_661/ANALIZ.md').exists():print(hashlib.sha256((P/'deep_661/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'661.csv'))
 return t[~t.block.str.contains('Q')]
f=ext('graph')
for y,u in f.groupby('block'):
 a=u[u.ready==1]
 print(y,len(u),len(a),'H',sum(a.g*a.a<0),'neg',sum((a.g<0)&(a.a>0)),'pos',sum((a.g>0)&(a.a<0)),'zeros',sum(a.g==0),sum(a.a==0),sum(a.r==0))
 print((a.r-a.a-a.g).abs().max(),((a.g-a.a)**2-2*(a.g*a.g+a.a*a.a)+a.r**2).abs().max())
p=ext('projection')
p['variance']=100*p.after/p.before
print(p[['block','h','signal','negative','positive','before','after','variance','rank']].to_string(index=False))
z=ext('params')
print(z[(z.h==22)&z.rule.isin(['SR','VR','AR'])].drop_duplicates(['block','rule'])[['block','rule','theta','scale']].to_string(index=False))
for k in ['loss','rmse','mae']:
 d=ext('ledger').pivot(index=['block','h'],columns='rule',values=k)
 print(k,(d[['XP','SR','VR','AR']]*[1,10000][int(k!='loss')]).to_string())
print((ext('decomposition').query('h==22').drop(columns=['branch','h']).set_index(['block','signal'])*1e6).to_string())
for file in [D/'freeze661.csv',P/'early_661'/'ledger.csv']:
 a=load(file);f=a.pivot(index=['branch','block','h'],columns='rule',values='sha256')
 print(file, (f.AC==f.VC).sum(),(f.SR==f.VU).sum())
print('PASS')
