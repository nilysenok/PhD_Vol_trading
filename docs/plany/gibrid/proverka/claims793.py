from run793 import *
seal('FREEZE793.txt')
d=load('detail793.csv');s=load('summary793.csv')
for a in [d,s]:
 a['share']=[float(F(int(x),int(y))) for x,y in zip(a.share_num,a.share_den)]
s['ext']=~s.block.str.contains('Q')
for group in [s,s[s.ext],s[~s.ext]]:
 print(group.groupby('channel')[['transfer','conflicts','share','lostS','addedS','lostL','addedL','nonzero']].sum())
print(s[s.ext].drop(columns=['share_num','share_den']).to_string(index=False,float_format=lambda x:f'{x:.12g}'))
print(s.groupby('channel').transfer.max())
print(d.groupby('channel')[['source','receiver','transfer']].sum())
print(d[~d.block.str.contains('Q')].groupby(['ticker','channel']).transfer.sum().unstack())
