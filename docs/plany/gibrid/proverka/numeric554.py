from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
for stage in ['INDEPENDENT','REPLAY']:
    path=root/f'NUMERICS_{stage}_554.csv'
    if not path.exists():continue
    print(stage)
    nums=pd.read_csv(path);assert len(nums)==27 and nums.n.sum()==752043
    print(nums.filter(regex='^max').max())
    exceeded=root/f'EXCEED_{stage}_554.csv'
    if exceeded.exists():
        a=pd.read_csv(exceeded)
        print(a.groupby(['period','h','col']).agg(bad=('delta','size'),maximum=('delta','max')))
        print('total',len(a),a.delta.max())
        assert (a.delta>a.limit).all()
