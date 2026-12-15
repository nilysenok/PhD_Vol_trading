from audit740 import *
parents={k:['XP','U',k+'L',k+'C']+(['PR'] if k!='P' else [])+(['GR'] if k=='N' else []) for k in CH}
def verdict(ch,table,names,br,h):
 controls=RULES[:5]+parents[ch][1:]
 success=np.array([table[rule]-table[FAM[ch]]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 data=load(D/'params740.csv')
 p=data[(data.branch==br)&(data.h==h)&(data.rule==FAM[ch])&(~data.block.str.contains('Q'))].iloc[0]
 valid=p.identified and p.theta<0
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(valid and success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
