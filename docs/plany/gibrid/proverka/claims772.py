from run772 import *
m,c,s,g=[load(D/f'{tag}772.csv') for tag in ['moments','compare','support','gate']]
print('failures',m.failed.sum(),'valid',c.valid.sum())
t=m[m.block.isin(['2016','2018'])]
print(s[s.block.isin(['2016','2018'])].to_string(index=False))
print(t.groupby(['block','h','part'])[['mu','cmag','gap','imag','jmag','beta','sse','dropT','dropC','dropL','dropI','dropJ']].mean().to_string())
z=c[c.block.isin(['2016','2018'])]
print(z.groupby(['block','h']).mean(numeric_only=True).to_string())
for k,t in t[t.h==22].groupby(['block','part']):
 print(k,'beta pos',sum(t.beta>0),'dropC > C',sum(t.dropC>t.cmag),'dropJ > J',sum(t.dropJ>t.jmag),'dropI > I',sum(t.dropI>t.imag))
 print(t[['ticker','cmag','gap','imag','jmag','beta','dropT','dropC','dropL','dropI','dropJ']].to_string(index=False))
