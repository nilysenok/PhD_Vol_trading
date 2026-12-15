from run779 import *
seal('FREEZE779.txt')
a=load('gradient779.csv')
g=load('gate779.csv')
print(g[g.passed!=0].to_string(index=False))
z=a.query("ticker=='ALL' and block in ['2016','2018']")
print(z[['block','h','signal','n','active','G','R_sign','T_sign','C_sign','C_min','C_max','C_abs','bound']].to_string(index=False,float_format=lambda x:f'{x:.10g}'))
print('max bound',a.bound.max())
print(g.groupby('role').apply(lambda p: (p.passed!=0).sum(),include_groups=False))
