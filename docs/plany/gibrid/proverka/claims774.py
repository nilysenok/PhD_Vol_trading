from run774 import *
seal('FREEZE774.txt')
a=load('annual774.csv').query("branch=='T2019'")
cols='days broken ready na nb nc unknown v1 v2'.split()
print(a.groupby('ticker')[cols].sum().to_string())
print(a[cols].sum())
print(a.groupby('year').unknown.sum())
print(a.groupby('year')[['v52','v53','v54']].sum()/unit)
print(a[['v'+str(j) for j in range(43,52)]].sum()/unit)
