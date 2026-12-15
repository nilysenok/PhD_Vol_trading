from pre754 import *
seal('PREFREEZE754.txt')
for tag,k in [('support',keys),('gate',['branch','h','phase'])]:
 a=load(D/f'{tag}754.csv');b=load(P/f'early_754/{tag}.csv')
 assert set(a)==set(b)
 verify(a,b,k)
print('PASS')
