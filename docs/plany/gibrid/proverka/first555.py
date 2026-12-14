"""Private first pass from raw data only, each prefix in an isolated process."""
import argparse
import krug555 as m
from krug555 import pd,ROOT
def run(period):
    m.FINAL_APPROVED=True
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=m.read_raw(end)
    p=m.pairs(raw)
    initial='2018-01-01' if period=='T2019' else '2016-01-01'
    start='2019Q2' if period=='T2019' else '2017Q2'
    directory=ROOT/'proverka/fit_555';directory.mkdir(exist_ok=True)
    for cut in [pd.Timestamp(initial),*[q.start_time for q in pd.period_range(start,end,freq='Q')]]:
        m.fit(p,cut)
        print(period,end,cut.date(),len(m.COEF),flush=True)
    pd.DataFrame(m.COEF).to_csv(directory/(period+'.csv'),index=False)
    pd.DataFrame(m.SOURCES).to_csv(directory/(period+'_sha.csv'),index=False)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('period',choices=['full','T2019','extended'])
    run(args.parse_args().period)
