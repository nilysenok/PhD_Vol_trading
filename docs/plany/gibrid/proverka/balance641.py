from score641 import *
l=load(D/'ledger641.csv')
x=l[l.rule=='XP']
complete=x.n==17*(x.days-x.h)
print(len(x),sum(complete))
print(x.loc[~complete,['branch','block','h','days','n']])
assert (complete==(x.block!='2015Q1')).all()
m=load(D/'members641.csv')
assert (m.loc[m.block=='2015Q1','n']==0).all()
print('Q1 zero-member, every remaining block maximal count PASS')
