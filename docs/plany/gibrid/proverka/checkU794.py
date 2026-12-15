from release794 import *
for paths in [(D/'ledger791.csv',D/'ledger794.csv'), (P/'early_791/ledger.csv',P/'early_794/ledger.csv')]:
 a,b=(load(p).query("rule=='U'").set_index(['branch','block','h'],verify_integrity=True).sort_index() for p in paths)
 assert len(a)==54 and a.sha256.equals(b.sha256)
 print('PASS 54',paths[1].relative_to(P))
