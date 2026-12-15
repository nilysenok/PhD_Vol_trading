from run732 import *
def get(tag):
 return pd.read_csv(D/(tag+'732.csv'),dtype={'block':str},float_precision='round_trip')
m=get('summary');c=get('coverage');s=get('slots')
x=m[~m.block.str.contains('Q')]
print(x.groupby(['block','part'])[SIG].mean().to_string(float_format=lambda t:f'{t:.12g}'))
print(x.groupby(['block','part'])[['ready','dates']].sum())
print(x.groupby(['block','part'])[['N','R','Z']].agg(lambda v:(v>1.e-12).sum()))
print(c[~c.block.str.contains('Q')].groupby('block').sum(numeric_only=True))
print(c.groupby('branch').sum(numeric_only=True))
for block,t in s[~s.block.str.contains('Q')].groupby('block'):
 print(block,t[['count','minimum','maximum','sets','single']].sum(),t.minimum.min(),t.maximum.max())
 print(t.groupby('k')['count'].sum().agg(['idxmin','min','idxmax','max']))
for part,t in m[(m.part!='unique')&(m.branch=='T2019')].groupby('part'):
 print(part,t.groupby('block')[['N','R','Z']].agg(['mean',lambda v:(v>1.e-12).sum()]).to_string())
print('PASS')
