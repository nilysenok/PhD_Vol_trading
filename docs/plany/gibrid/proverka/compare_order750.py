from run750 import *
seal('ORDERFREEZE750.txt')
seal('FREEZE750.txt')
assert (D/'ORDER750_0.txt').read_bytes()==(D/'ORDERREPLAY750_0.txt').read_bytes()
assert (D/'RUN750_0.txt').read_bytes()==(D/'REPLAY750_0.txt').read_bytes()
for tag,key in [('market','branch block'),('signatures','branch block h base'),('support','branch block h base ticker'),('gate','branch h base')]:
 def table(f):return load(f).set_index(key.split(),verify_integrity=True).sort_index()
 a=table(D/('signatures_order750.csv' if tag=='signatures' else f'{tag}750.csv'));b=table(P/'early_750'/f'{tag}.csv')
 assert set(a)==set(b),(a.columns,b.columns)
 assert a.index.equals(b.index)
 for k in a:pd.testing.assert_series_equal(a[k],b[k],check_exact=True,check_dtype=False)
 print(tag,len(a),a.size,'PASS')
