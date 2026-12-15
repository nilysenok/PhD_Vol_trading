from pre704 import *
a=pd.read_csv(D/'support704.csv',dtype={'block':str})
print(a[(a.active==0)&(a.block!='2015Q1')].iloc[:,:23].to_string(index=False))
print(a[~a.block.str.contains('Q')].groupby(['branch','h']).reliable.sum())
print(a.groupby(['branch','block','h'])[['n','parent_dates','parent_d0','parent_d1','usable']].min().to_string())
