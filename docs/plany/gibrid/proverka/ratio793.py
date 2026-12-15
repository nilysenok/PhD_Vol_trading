from run793 import *
seal('FREEZE793.txt')
d=load('detail793.csv');s=load('summary793.csv')
for a in s[~s.block.str.contains('Q')].itertuples():
 t=d[(d.block==a.block)&(d.h==a.h)&(d.channel==a.channel)&(d.transfer>0)]
 v=F(int(a.share_num),17*int(a.share_den))
 print(a.block,a.h,a.channel,a.transfer,float(v),f'{float(v):.5f}',*t.ticker)
