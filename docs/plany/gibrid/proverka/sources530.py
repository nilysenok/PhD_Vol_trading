import pandas as pd
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
key=['end','ticker']


def compare(final):
    ref=(HERE.parent/('deep_530' if final else 'early_530'))/'sources.csv'
    mine=HERE/('SOURCES_530.csv' if final else 'early_530/sources.csv')
    a=pd.read_csv(mine)
    if final:a=pd.concat([a,pd.read_csv(HERE/'early_530/sources.csv')])
    b=pd.read_csv(ref)
    pd.testing.assert_frame_equal(a.set_index(key,verify_integrity=True).sort_index(),b.set_index(key,verify_integrity=True).sort_index(),check_exact=True)
    assert len(a)==(85 if final else 34)
    print('PASS S02',len(a),'normalized row counts and SHA256')


if __name__=='__main__':compare('--final' in sys.argv)
