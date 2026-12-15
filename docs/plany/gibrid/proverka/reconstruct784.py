from release784 import *
seal('FREEZE784.txt')
for own in [True,False]:
 def data(num):
  tab=load(D/f'ledger{num}.csv' if own else P/f'early_{num}/ledger.csv')
  pick=tab.rule.isin(['B','XP','T','P','OR','F0','U_F','V_F','W_F','K_F'])
  return tab[pick].set_index(['branch','block','h','rule'],verify_integrity=True).sort_index()
 a=data(783);b=data(784);assert len(a)==len(b)==540
 pd.testing.assert_frame_equal(a,b,check_exact=True)
 print('own' if own else 'author',len(a),a.sha256.eq(b.sha256).sum())
print('PASS')
