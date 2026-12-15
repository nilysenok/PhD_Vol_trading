"""Same independent X/response, deterministic normal-equation accumulation; no author beta."""
from pathlib import Path
import shutil
import pandas as pd
import krug561 as m

def main():
    m.EARLY_APPROVED=True;m.NORMAL_ORDER=True
    p=pd.read_pickle(m.ROOT/'proverka/HISTORY_561_full.pkl')
    assert (m.ROOT/'proverka/ADMISSION_561.csv').exists()
    archive=m.OUT/'third_independent_lstsq';archive.mkdir(exist_ok=True)
    for path in m.OUT.glob('*.csv'):
        if not (archive/path.name).exists():shutil.copy2(path,archive/path.name)
    m.SOURCES[:]=pd.read_csv(archive/'sources.csv').to_dict('records')
    m.read_raw=lambda end:p[p.tp.le(pd.Timestamp(end))].copy()
    m.pairs=lambda raw:raw
    m.early()
if __name__=='__main__':main()
