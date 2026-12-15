"""Compare directional fields at their declared aggregate/name export scope."""
from compare import *
a=read(OWN/'ledger_extra.csv.gz');b=read(AUTHOR/'R14_EARLY_LEDGER.csv.gz');b=b.loc[b.kind.isin(['name','contrast'])];key=['branch','block','h','kind','rule','ticker']
directional=[t+s for t in ('up','down') for s in ('','_losses','_ties','_harm','_gain')]
assert b.loc[b.kind.eq('name'),directional].isna().all().all()
common=[c for c in a if c not in key and c not in directional]
r=compare(a,b,key,common)
r += compare(a.loc[a.kind.eq('contrast')],b.loc[b.kind.eq('contrast')],key,directional)
mc=read(OWN/'date_max_cert.csv.gz');own=read(OWN/'R14_EARLY_LEDGER.csv.gz');own=own.loc[own.kind.eq('contrast')].rename(columns={'without_date':'largest_tp'})
compare(mc,own,['branch','block','h','rule'],['largest_tp'],True);compare(mc,b.loc[b.kind.eq('contrast')],['branch','block','h','rule'],['largest_tp'],True)
pd.DataFrame(r).to_csv(HERE/'COMPARISON_EXTRA.csv.gz',index=False,compression='gzip')
print('PASS936contrast/name extra fields,324aggregate directional sets,324exact maximum-date certificates')
# Unlike aggregate directional counts, all independent per-name gain/harm fields are checked above.
