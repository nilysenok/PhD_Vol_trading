from audit706 import *
for dir in (D,P):
 def fetch(num):
  return load(D/('freeze%d.csv'%num) if dir==D else P/('early_%d'%num)/'ledger.csv')[['branch','block','h','rule','days','sha256']]
 old=fetch(705);new=fetch(706)
 pd.testing.assert_frame_equal(old,new[new.rule.isin(OLD)].reset_index(drop=True))
 for b in (old,new):
  assert len(b.query("block=='2015Q1'"))==6*b.rule.nunique()
  for _,h in b[b.block=='2015Q1'].groupby(['branch','h']):
   assert h.loc[~h.rule.isin(['B','OR','T','P'])].sha256.nunique()==1
 print('PASS',dir,len(old),len(new))
