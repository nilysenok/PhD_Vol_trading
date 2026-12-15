from score658 import *
for file in [D/'ledger658.csv',P/'early_658'/'ledger.csv']:
 a=load(file);print(file)
 for (br,y,h),t in a.groupby(['branch','block','h']):
  loss=t.set_index('rule').loss
  for s in 'SVA':
   rule=s+'R'
   alt='B XP T P OR G F'.split()+[s+k for k in 'EKDL']
   gap=loss.loc[alt]-loss[rule]
   if gap.min()>1e-10:print(br,y,h,s,gap.min(),gap.idxmin(),loss.sort_values().iloc[:4].to_dict())
