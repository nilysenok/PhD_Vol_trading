from pre707 import *
a=pd.read_csv(D/'annual707.csv')
b=pd.read_csv(D/'support707.csv',dtype={'block':str})
print(a.groupby(['branch','year'])[['requests','S_ok','L_ok','days','complete']].sum())
print(a.groupby(['branch','year'])[['S_ok','L_ok','run']].agg(['min','max',lambda x:(x>0).sum()]))
sub=a[a.branch=='T2019']
print(sub.groupby('ticker')[['requests','S_ok','L_ok','days','complete']].sum())
print(sub.groupby('ticker').run.max())
miss=sub.filter(regex='^miss').sum()
print(miss.to_string())
print(b[~b.block.str.contains('Q')].groupby(['block','h','mode']).agg({'pairs':'sum','pooled':'max','active':'sum','usable':'sum'}))
print('PASS')
