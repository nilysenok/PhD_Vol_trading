"""Independent arithmetic contrasts of already published REZ tables only."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


def contrasts(q319,q321,q322,q323):
 return q322-q321,q323-q321,q319-q322-q323+q321


def audit():
 tables={n:pd.read_csv(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']) for n in (319,321,322,323)}
 stored=pd.read_csv(ROOT/'deep_323/CONTRAST.csv').set_index(['period','h','k'])
 assert len(stored)==18 and set(stored.index.get_level_values('period'))=={'full','T2019'}
 out=[]
 for period in ('full','T2019'):
  for h in (1,5,22):
   for k in (5,22,63):
    loss=[float(tables[n].loc[(period,h,f'H{n}_P{k}'),'m17']) for n in (319,321,322,323)]
    values=contrasts(*loss)
    np.testing.assert_allclose(values,stored.loc[(period,h,k),['freq','size','interaction']],rtol=1e-12,atol=1e-14)
    out.append(dict(period=period,h=h,k=k,freq=values[0],size=values[1],interaction=values[2]))
 pd.DataFrame(out).to_csv(Path(__file__).with_name('CONTRAST_321_323_INDEPENDENT.csv'),index=False)
 print('PASS 18 published contrast rows /54 scalars, no new forecasts, metrics or selection')


if __name__=='__main__':audit()
