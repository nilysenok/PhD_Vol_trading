from run775 import *
seal('FREEZE775.txt')
a=load('counts775.csv').query("side=='new' and block in ['2016','2018']")
m=load('geometry775.csv')
s=load('support775.csv')
print(m.groupby(['signal','strong'])[['rank','without','raw','rms']].agg(['min','max']).to_string())
print(m[m.block.isin(['2016','2018'])].to_string(index=False))
print(s.query('n>0 and strict==0').to_string(index=False))
print(s.query('n>0').groupby('signal')[['old_p_min','old_n_min','new_p_min','new_n_min']].min())
for key,rows in a.groupby(['block','h']):
 print(key,rows.n.sum(),rows['tail'].sum(),rows.ready.sum())
 for col in 'rt':
  total=rows[col].sum()
  sums=rows[[col+str(j) for j in range(7)]].sum()
  print(col,total,'parts',sums.values,'shares',100*sums.values/total)
  ue=(rows[col+'0']+rows[col+'1'])/rows[col]*100
  print('ue',(sums.iloc[0]+sums.iloc[1])/total*100,*[(rows.ticker.loc[ix],ue.loc[ix]) for ix in [ue.idxmin(),ue.idxmax()]])
