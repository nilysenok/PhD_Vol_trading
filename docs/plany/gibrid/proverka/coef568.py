from compare568 import *
a=pd.concat([pd.read_csv(root/f,float_precision="round_trip") for f in ('early_568/coef.csv','COEF_568.csv')])
x=a.drop_duplicates().set_index(coef_key,verify_integrity=True).sort_index()
assert len(x)==45*3*17*4*3
y=read(root.parent/'deep_568/COEF.csv',coef_key)
check(x,y)
frozen=read(root.parent/'early_568/COEF.csv',coef_key)
pd.testing.assert_frame_equal(y.loc[frozen.index],frozen,check_exact=True)
print('frozen cutoffs and duplicate prefixes agree',len(a),len(x))
z=pd.read_csv(root/'COVER_568.csv')
assert not z.duplicated(['period','h','ticker','date']).any()
print(z.groupby(['period','h']).agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique')))
