from run787 import *
seal('FREEZE787.txt');seal('FREEZE786.txt')
t=load('annual787.csv')
q=load('annual786.csv')
key=['branch','ticker','year']
t=t.merge(q[key+['ready']].rename(columns={'ready':'pair'}),on=key,validate='1:1')
cols='days broken ready nf np ns positive rp rs pair'.split()
for br,tab in t[t.year>2014].groupby('branch'):
 print(br,tab[cols].sum().to_dict());print(tab.groupby('year')[cols].sum().to_string())
 print(tab.groupby('ticker')[cols].sum().to_string())
print(load('gate787.csv').to_string(index=False))
s=load('support787.csv')
print(s[~s.block.str.contains('Q')].drop(columns='sha256').to_string(index=False))
