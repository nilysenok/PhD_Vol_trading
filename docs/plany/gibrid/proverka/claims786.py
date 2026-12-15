from run786 import *
seal('FREEZE786.txt')
A=load('annual786.csv')
cols="days broken ready nx nd nm single p0 p1 p2 v0 v1".split()
for br,t in A.groupby('branch'):
 print(br,t[cols].sum().to_dict());print(t.groupby('year')[cols].sum().to_string())
 z=t.groupby('ticker')[cols].sum()
 print(z.to_string())
print(load('gate786.csv').to_string(index=False))
s=load('support786.csv')
print(s[~s.block.str.contains('Q')].to_string(index=False))
