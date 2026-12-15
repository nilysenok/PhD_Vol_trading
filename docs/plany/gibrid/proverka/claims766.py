from run766B import *
g,s,c=[load(D/f'{tag}766.csv') for tag in ('geometry','support','counts')]
g['ratio']=g.rms/g.raw
print(g.groupby(['signal','strong'])[['n','rank','without','raw','rms','ratio']].agg(['min','max']).to_string())
print(g[g.block.isin(['2016','2018'])].to_string(index=False))
print(s[s.active==1].groupby(['signal','h']).min(numeric_only=True).to_string())
t=c.query("side=='new' and block in ['2016','2018']")
m=['n','zero','positive','ordinary']
print(t.groupby(['signal','h','block'])[m].agg(['min','sum']).to_string())
print(c.query("signal=='l' and side=='new' and h==22 and n>0 and (positive==0 or zero==0 or ordinary==0)").to_string(index=False))
print(t[t.n==0].to_string(index=False))
