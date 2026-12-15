from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
for stage in ['INDEPENDENT','REPLAY']:
    path=root/f'NUMERICS_{stage}_559.csv'
    if not path.exists():continue
    print(stage)
    nums=pd.read_csv(path);assert len(nums)==27 and nums.n.sum()==752043
    print(nums.filter(regex='^max').max())
    exceeded=root/f'EXCEED_{stage}_559.csv'
    if exceeded.exists():
        a=pd.read_csv(exceeded)
        print(a.groupby(['period','h','col']).agg(bad=('delta','size'),maximum=('delta','max')))
        print('total',len(a),a.delta.max())
        assert (a.delta>a.limit).all()
raw=pd.read_csv(root/'NUMERICS_RAW_559.csv',float_precision='round_trip')
ref=root/'NUMERICS_INDEPENDENT_559.csv'
if (root/'NUMERICS_REPLAY_559.csv').exists():ref=root/'NUMERICS_REPLAY_559.csv'
assert len(raw)==54
key=['period','h','k']
assert raw.groupby(key).size().eq(2).all()
ordered=raw.drop_duplicates()
assert len(ordered)==27 and ordered.n.sum()==752043
pd.testing.assert_frame_equal(ordered,pd.read_csv(ref,float_precision='round_trip'),check_exact=True)
ordered.to_csv(root/'NUMERICS_559.csv',index=False)
assert (root/'NUMERICS_559.csv').read_bytes()==ref.read_bytes()
print('PASS 54 raw calls, 27 distinct independent panel checks, 752043 positions, verified stage identical')
