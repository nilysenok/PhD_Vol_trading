from run711 import *
annual=load(D/'annual711.csv')
rows=load(D/'rows711.csv');gates=load(D/'gate711.csv');support=load(D/'support711.csv')
print(annual.loc[annual.branch=='T2019'].groupby('year').sum(numeric_only=True))
print(gates[~gates.passed.astype(bool)])
ext=rows[~rows.block.str.contains('Q')]
print(ext.groupby(['block','channel','h'])[['pairs','partial','resolved','z0','z1','z2']].sum())
print(ext.groupby(['block','channel','h']).sign.value_counts(dropna=False).unstack(fill_value=0))
print(support[~support.block.str.contains('Q')].groupby(['block','channel','h','mode'])[['pairs','usable']].sum())
print(support[(support.block=='2015Q2')&(support.branch=='full')].groupby(['channel','h','mode']).min(numeric_only=True).to_string())
print('PASS')
