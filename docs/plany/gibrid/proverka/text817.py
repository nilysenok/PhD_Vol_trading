import pandas as pd
a=pd.read_csv('panel817.csv',float_precision='round_trip')
b=pd.read_csv('personal817.csv',float_precision='round_trip')
print(a.groupby('rule')[['S','A','D','n','away','toward','hit','toB','toX']].sum())
print(a.drop(columns=['branch','n','equal','tie','still']).to_string(index=False,float_format='%.9g'))
print(a.groupby('rule')[['eff','share','fresh','shrink0','shrink1','first']].agg(['min','max']).T)
print(b.groupby('rule')[['eff','share','fresh','shrink0','shrink1','first']].agg(['min','max']).T)
print(b.assign(positive_d=b.direction>0,negative_d=b.direction<0,positive_t=b.total>0).groupby(['rule','block','h'])[['positive_d','negative_d','positive_t']].sum())
