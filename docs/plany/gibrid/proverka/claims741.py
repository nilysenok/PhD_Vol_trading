from pre740 import D,pd,load
s,p,a,f=[load(D/f'{x}741.csv') for x in ('summary','pairs','axes','spectrum')]
print(s.groupby(['r','c','names','zrank','rcommon','zero']).size())
print(s[['stable','reconstruction','spread']].max())
print(s[~s.block.str.contains('Q')].to_string(index=False))
print(p[p.match==0][['train','now','peak']].agg(['min','max']))
print(p[~p.block.str.contains('Q')].groupby(['block','h'])[['train','now','peak']].agg(['min','max']))
print(a[(a.block=='2015Q2')&(a.h==22)])
print(a[~a.block.str.contains('Q')].to_string(index=False))
print(a.query('clipped>0').to_string(index=False))
print(f[(f.branch=='full')&(f.block=='2015Q2')&(f.h==22)].pivot(index='j',columns='kind',values='value').iloc[[0,1,2,3,5,6,34,35,36,40,41]])
print(s.groupby(['T','r','bound','zrank']).size())
