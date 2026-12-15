"""K591 early transfer inventory, exact identifiers and prior-source SHA."""
from pathlib import Path
import hashlib,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
KEY=['branch','block','h','k','field'];FIELDS=['a5','new5','t5','p5','a22','new22','t22','p22']
def run():
 q=pd.read_csv(R/'g006/knowledge/TRANSFER_588.csv',float_precision='round_trip')
 assert len(q)==1296 and q['round'].eq(588).all() and q.attempts.eq(1).all() and q.openings.eq(0).all()
 assert q.source.eq('early_588/transfer.csv').all()
 sha=hashlib.sha256((R/'early_588/transfer.csv').read_bytes()).hexdigest();assert q.sha256.eq(sha).all()
 own=pd.read_csv(R/'proverka/early_588_repeat/transfer.csv',float_precision='round_trip').melt(id_vars=['branch','block','h','k'],value_vars=FIELDS,var_name='field',value_name='value').set_index(KEY).sort_index()
 b=q.set_index(KEY,verify_integrity=True).sort_index();pd.testing.assert_index_equal(own.index,b.index);np.testing.assert_allclose(own.value,b.value,rtol=1e-12,atol=1e-14)
 print('PASS1296early inventories, fixed8fields×162, allattempt1/opening0, sourceSHA',sha)
if __name__=='__main__':run()
