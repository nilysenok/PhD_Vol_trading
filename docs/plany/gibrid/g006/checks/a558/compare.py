"""Compare only registered A558 source metadata and summaries."""
from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
SOURCE=OUT.parents[1]/'parts/a558'
KEY=['end','ticker']


def main():
    own=pd.read_csv(OUT/'summary.csv').set_index(KEY).sort_index()
    primary=pd.read_csv(SOURCE/'summary.csv').set_index(KEY).sort_index()
    pd.testing.assert_index_equal(own.index,primary.index)
    assert len(own)==len(primary)==85 and own.index.is_unique and primary.index.is_unique
    for a,b in [('n','n'),('zero_n','zeros'),('has_bv','has_bv'),('first','first'),('last','last'),('err_rv','fail_rv'),('err_jump','fail_jump'),('err_bv','fail_bv'),('err_i','fail_indicator'),('err_add','fail_identity'),('zero_err','fail_zero_parts')]:
        np.testing.assert_array_equal(own[a],primary[b],err_msg=b)
    for c in ('rv','jump','bv'):np.testing.assert_array_equal(own['zero_'+c+'_err'],primary['fail_'+c+'_zero'])
    assert own[['absent','extra','nonfinite','negative','above']].eq(0).all().all()
    for c in ('rv','jump','bv'):
        assert own['max_'+c].ge(0).all() and primary['max_'+c].ge(0).all()
        assert own['max_'+c].le(own['tolerance_max_'+c]).all()
        assert primary['max_'+c].le(own['tolerance_max_'+c]).all()
        print(c,'independent maximum',own['max_'+c].max(),'author maximum',primary['max_'+c].max())
    ours=pd.read_csv(OUT/'sources.csv').set_index(KEY).sort_index()
    theirs=pd.read_csv(SOURCE/'sources.csv').set_index(KEY).sort_index()
    pd.testing.assert_index_equal(ours.index,theirs.index)
    for col in ('rv_sha','rows','sha256','source_sha'):
        np.testing.assert_array_equal(ours[col],theirs[col],err_msg=col)
    assert ours.rv_sha.groupby(level=0).nunique().eq(1).all()
    assert ours.s01_sha.groupby(level=0).nunique().eq(1).all()
    prefix=pd.read_csv(OUT/'prefix.csv');assert len(prefix)==68 and prefix.exact.eq(True).all()
    print('PASS85 registered summary rows,85source rows; all bar/RV/S01 SHA identical; 68 exact prefixes; no row deleted')
    print('Derived-output hashes are not raw-input admission hashes: independent fsum and author reduction may differ in last bits, within registered tolerance; indicator exact.')

if __name__=='__main__':main()
