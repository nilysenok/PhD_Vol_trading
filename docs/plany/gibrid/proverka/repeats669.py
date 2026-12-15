from score669 import *
for a,b in [(D/'freeze668.csv',D/'freeze669.csv'),(P/'early_668/ledger.csv',P/'early_669/ledger.csv')]:
 p=load(a).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 q=load(b).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(p)==len(q)==54
 for r in ['SL','VL','AL']:
  assert (p.VR==q[r]).all()
 print(a,b,'162 PASS')
for a,b in [(D/'graph668.csv',D/'graph669.csv'),(P/'early_668/graph.csv',P/'early_669/graph.csv')]:
 p=load(a).sort_values(['branch','block','s','ticker'])
 q=load(b).sort_values(['branch','block','s','ticker'])
 pd.testing.assert_frame_equal(p.reset_index(drop=True),q[p.columns].reset_index(drop=True),check_exact=True)
 print(a,b,len(p),'PASS')
