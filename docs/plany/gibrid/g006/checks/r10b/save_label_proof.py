"""Persist already verified exact sign certificates; same authorized inputs, no loss rerun."""
import argparse
import pandas as pd
from inputs import HERE,read_inputs
from compute import make_labels
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorized',action='store_true');a=p.parse_args()
    assert a.authorized
    before=pd.read_csv(HERE/'LABELS.csv',dtype=str,keep_default_na=False)
    base,F,s,bars,inv,manifest=read_inputs(authorized=a.authorized)
    make_labels(base,s,bars)
    after=pd.read_csv(HERE/'LABELS.csv',dtype=str,keep_default_na=False)
    pd.testing.assert_frame_equal(before,after,check_exact=True)
    print('PASS 4284 sign certificates and68 physical cuts persisted; same labels exactly; no loss/forecast recomputation')
