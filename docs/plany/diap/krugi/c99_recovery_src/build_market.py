import sys,pickle
from pathlib import Path
import pandas as pd
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_dannye as D, c_dividendy as DV, c_indeks as IX
k=D.GRANICA_RAZRABOTKI
b=D.chitat_bary('M10',k,D.PUTI,D.BUMAGI)
xs=[b]
for p in sorted((ROOT/'data/run/diap_dop_c73').glob('*.parquet')):
 x=pd.read_parquet(p,filters=[('timestamp','<=',pd.Timestamp('2021-12-30 23:59:59'))]).rename(columns={'timestamp':'vremya'})
 x.insert(0,'ticker',p.stem);xs.append(x)
b=pd.concat(xs,ignore_index=True)
assert b.ticker.nunique()==47 and b.vremya.max()<pd.Timestamp('2021-12-31')
r=D.sobrat_rynok(b,D.chitat_imoex(D.PUTI['imoex'],k),D.stavka('razrabotka','osnovnoj'),'M10','razrabotka',k,dividendy=DV.zagruzit(k),indeks=IX.chitat(D.PUTI['imoex'],k))
with open(Path(__file__).parent/'c85s_S6/rynok.pkl','wb') as f:pickle.dump(r,f,protocol=5)
print('market47 rebuilt',len(r['bumagi']),max(x.vremya.max() for x in r['bary'].values()))
