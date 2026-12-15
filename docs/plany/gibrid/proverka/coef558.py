from compare558 import *
allcoef=pd.concat([read(dst/'coef.csv'),read(root/'proverka/COEF_558.csv')],ignore_index=True)
key=['cut','h','ticker','k','model']
a,b=compare('all 45 cuts',key,allcoef.drop_duplicates(),read(root/'deep_558/COEF.csv'))
assert len(a)==45*17*3*9
out=certificate(a,b)
out.rename('projected').to_csv(root/'proverka/KKT_558.csv')
early=table(read(src/'COEF.csv'),key)
pd.testing.assert_frame_equal(b.loc[early.index],early,check_exact=True)
print('Exact common solutions across independent reads',len(allcoef),len(early))
for name,formerly,keys in [('MOM','calibration',['k']),('MEAS','scales',['ticker','k'])]:
    v=pd.concat([read(dst/f'{formerly}.csv'),read(root/f'proverka/{name}_558.csv')])
    assert len(v.end.unique())==5
    uniq=table(v.drop(columns='end').drop_duplicates(),keys)
    print('PASS same history for',name,len(uniq))
a=read(root/'proverka/COVER_558.csv')
assert not a.duplicated(['period','h','date','ticker']).any()
print(a.groupby(['period','h']).agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique')))
print('PASS coverage')
