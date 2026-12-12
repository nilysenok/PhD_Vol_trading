"""Стандартные f/sigma и контрольные суммы пакета H37_G."""
import argparse
import hashlib
import numpy as np
import pandas as pd
from .paket_h37_core import DOC,DATA,KEY,PERIODS
from . import paket_dannye as provider,puti


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    outputs={}
    for h in (1,5,22):
        for period in PERIODS:
            p=pd.read_parquet(DATA/f'H37_G_{period}_h{h}.parquet')
            sig=p[['ticker','date','tp','H37_G']].rename(columns={'H37_G':'f'}).assign(sigma=np.sqrt(p.H37_G))
            outputs[f'SIGMA_H37_G_{period}_h{h}.parquet']=sig
            if period=='extended':
                outputs[f'SIGMA_H37_G_h{h}.parquet']=sig
                urez=p.loc[p.date.dt.year.le(2025),KEY+['H37_G','loss']].rename(columns={'H37_G':'f'}).reset_index(drop=True)
                outputs[f'UREZ_H37_G_h{h}.parquet']=urez
    for name,p in outputs.items():
        path=DATA/name
        if args.check:pd.testing.assert_frame_equal(pd.read_parquet(path),p)
        else:p.to_parquet(path,index=False)
    hashes=''.join(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n' for path in sorted(DATA.glob('*.parquet')))
    path=DATA/'SHA256SUMS.txt'
    if args.check:
        if path.read_text()!=hashes:raise AssertionError('Изменились файлы стратегий')
    else:path.write_text(hashes)
    sources=[]
    for h in (1,5,22):
        for period in PERIODS:
            path=DATA.parent.parent/f'krug_37/H37_G_{period}_h{h}.parquet'
            sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for h in (1,5,22):
        panel=provider.zagruzit(h,'Y2026',None,'H37_G',puti.REPO/'data/regen/gl3v_gibrid/panel_r7')
        path=provider.fajl_paneli(puti.REPO/'data/regen/gl3v_gibrid/panel_r7','Y2026',h)
        normalized=panel[['ticker','date','tp','rv','f_xgb']].to_csv(index=False).encode()
        sources.append(dict(path=str(path)+'#XGBoost benchmark slice',sha256=hashlib.sha256(normalized).hexdigest()))
    table=pd.DataFrame(sources)
    if args.check:pd.testing.assert_frame_equal(pd.read_csv(DOC/'SOURCE_MANIFEST.csv'),table)
    else:table.to_csv(DOC/'SOURCE_MANIFEST.csv',index=False)
    print(len(outputs),'стандартных файлов; исходных хешей:',len(sources),flush=True)


if __name__=='__main__':main()
