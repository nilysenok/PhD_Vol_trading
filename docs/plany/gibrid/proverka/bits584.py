from pathlib import Path
import pandas as pd
import argparse
ROOT=Path(__file__).resolve().parents[1]
def compare(final):
    if final:assert (ROOT/'proverka/VERDIKT_EARLY_584.md').exists()
    table=pd.read_csv(ROOT/('proverka/GRID_584.csv' if final else 'proverka/early_584/sources.csv'))
    ref=pd.read_csv(ROOT/('deep_584/BITS.csv' if final else 'early_584/BITS.csv'))
    keys=['end','ticker','h']
    assert len(table)==len(ref)==17*3*(3 if final else 2) and not ref.duplicated(keys).any()
    assert table.identity_scaled.max()<=1e-11
    pd.testing.assert_frame_equal(table[ref.columns].set_index(keys).sort_index(),ref.set_index(keys).sort_index(),check_exact=True)
    print('PASS independent bit hashes',len(table),'max scaled residual',table.identity_scaled.max())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final-approved',action='store_true');compare(p.parse_args().final_approved)
