from run777 import *
seal('FREEZE777.txt')
x=load('clock777.csv');y=load('support777.csv')
print(y.query("signal=='f'").drop(columns='sha256').to_string(index=False))
cols=['days',*[f'v{j}' for j in range(17)],'both','fresh']
print(x.groupby(['branch','block'])[cols].sum().to_string())
print(x.query("branch=='full' and block=='2015Q1'").to_string(index=False))
print(y.query("signal=='l' and block in ['2016','2018']").to_string(index=False))
