from run665 import *
t=pd.read_csv(D/'support665.csv',float_precision='round_trip')
print(t.groupby(['branch','signal','h']).active.sum())
print(t.active.sum(),len(t))
for c in 'LEGUC':
 u=t[(t.signal=='A')&(t.h==22)&(t.daysR>=22)]
 print(c,(1-u['cosine'+c]).min(),(1-u['cosine'+c]).max())
print(t[(t.signal=='A')&(t.h==22)][['branch','block','daysR','minR','current','cosineU','active']].to_string(index=False,float_format='%.16f'))
