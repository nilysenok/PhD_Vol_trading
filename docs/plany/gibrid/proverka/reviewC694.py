from scoreC694 import *
def sheet(name):return load(D/(name+'694.csv'))
def ext(name):
 q=sheet(name);return q[~q.block.str.contains('Q')]
p=ext('ledger').pivot(index=['block','h'],columns='rule',values='loss')
u=p.rsub(p.XP,axis=0)*1.e6
print('n',sheet('ledger').n.sum(),sheet('ledger').days.sum()*17)
print(u.to_string(float_format='%.5f'))
print(sheet('decision').to_string(index=False))
g=sheet('ledger').pivot(index=['branch','block','h'],columns='rule',values='loss')
for s in 'SVA':
 controls=RULES[:5]+[s+r for r in 'LEGDC']+list('UKJ')
 w=(g[controls].min(1)-g[s+'R'])*1.e6
 print('wins',s,w[w>1.e-4])
 print('controls',s,(g[controls].sub(g[s+'R'],axis=0).loc[(slice(None),['2016','2018'],22),:]*1.e6).to_string())
a=ext('counts').groupby(['block','h','rule'])[['capped','observed']].sum()
print(a.capped.unstack().to_string())
print((100*a.capped/a.observed).unstack().to_string())
print('all cap',sheet('counts')[['capped','observed']].sum())
l=ext('ledger').query("h==22 and rule in ['XP','SR','VR','AR']")
print((l[['rmse','mae']]*1.e4).to_string())
d=ext('decomposition').query('h==22')
print((d[['level','sorting','cost','within_date','between_date','gain']]*1.e6).to_string())
for s in 'SVA':
 for y,t in ext('groups').query('h==22').groupby('block'):
  mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
  delta=(mat.XP-mat[s+'R'])*1e6
  names=delta.loc['ticker'];months=delta.loc['month']
  print(y,s,'names',sum(names>0),names.idxmin(),names.min(),names.idxmax(),names.max(),'months',sum(months>0),months.idxmax(),months.max(),months.idxmin(),months.min(),'t',delta.loc['t'].to_dict())
a=ext('gains').query('h==22')
print(a[['block','signal','up','false_up']])
print(a[['best_s','best_v','cost']]*1.e6)
for path in [D/'freezeC694.csv',P/'early_694/ledger.csv']:
 df=load(path)
 q=df[df.block.str.contains('Q')]
 x=q[q.branch=='full'].drop(columns=['branch']).sort_values(['block','h','rule']).reset_index(drop=True)
 y=q[(q.branch!='full')&q.block.isin(x.block)].drop(columns=['branch']).sort_values(['block','h','rule']).reset_index(drop=True)
 pd.testing.assert_frame_equal(x,y,check_exact=True)
 print(path,len(df),len(x))
print('PASS')
