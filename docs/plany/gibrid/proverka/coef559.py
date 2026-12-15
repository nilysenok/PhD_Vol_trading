from compare559 import *
from cert559 import verify
def assemble():
    own=pd.concat([read(dst/'coef.csv'),read(root/'proverka/COEF_559.csv')],ignore_index=True)
    ref=read(root/'deep_559/COEF.csv')
    assert check_coef(own,ref,'allcoef')
    assert len(ref)==45*17*3*10
    frozen=table(read(src/'COEF.csv'),key)
    pd.testing.assert_frame_equal(table(ref,key).loc[frozen.index],frozen,check_exact=True)
    cov=read(root/'proverka/COVER_559.csv')
    assert not cov.duplicated(['period','h','date','ticker']).any()
    print(cov.groupby(['period','h']).agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique')))
    print('PASS identical support' if cov.equals(read(root/'proverka/COVER_558.csv')) else 'support differs')
def all_normal():
    m.FINAL_APPROVED=True
    ref=table(read(root/'deep_559/COEF.csv'),key)
    out=[]
    for end,start,init in [('2019-12-31','2019Q2','2018-01-01'),('2025-12-31','2017Q2','2016-01-01'),('2026-02-03','2017Q2','2016-01-01')]:
        p=m.pairs(m.read_raw(end))
        for cut in [pd.Timestamp(init),*[q.start_time for q in pd.period_range(start,end,freq='Q')]]:
            verify(p,cut,ref,out)
        print('normal',end,len(out),flush=True)
    allrows=pd.concat([read(dst/'normal.csv'),pd.DataFrame(out)],ignore_index=True)
    allrows.to_csv(root/'proverka/KKT_559.csv',index=False)
    got=table(allrows.drop_duplicates(),key)
    pd.testing.assert_index_equal(got.index,ref[ref.active].index)
    print('PASS normal',len(got),len(allrows),got.ours.max(),(got.ours/got.limit).max())
if __name__=='__main__':
    all_normal()
    if (root/'proverka/COEF_559.csv').is_file():assemble()
