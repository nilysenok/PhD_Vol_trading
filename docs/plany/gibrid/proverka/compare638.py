from run638 import D,P
import pandas as pd
def compare(name,df,ids,n):
 a=pd.read_csv(P/'early_638'/(name+'.csv'))
 assert len(a)==len(df)==n
 l=df[a.columns].set_index(ids).sort_index().astype(int)
 r=a.set_index(ids).sort_index().astype(int)
 assert l.index.is_unique and r.index.is_unique
 pd.testing.assert_frame_equal(l,r,check_exact=True)
 print(name,len(l),l.size,'PASS')
s=pd.read_csv(D/'fullsupport638.csv')
assert ((s.train==0)==(s.lowest==0)).all()
s['trained']=17*(s.lowest>0).astype(int)
compare('support',s.drop(columns=['transitions']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','train':'training_days','current':'personal','feedback':'active'}),['branch','block','h'],48)
d=pd.read_csv(D/'diag638.csv')
compare('coverage_diag',d,['block','h','ticker'],204)
print(d[d.active==0])
print(d.groupby('h')[['total','grid','peak','direct','both','active']].sum())
