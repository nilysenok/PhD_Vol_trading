"""K837 support only: dates, source quality and cohort receipt counts."""
from hashlib import sha256
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,source
from .screen832 import EXPECTED
from . import queue834 as r

OUT=ROOT/'early_834'


def main():
    repo=ROOT.parents[2];card=ROOT/'kartochki/K837_krug834.md'
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=repo).strip()==b'gl3-v-gibrid'
    assert subprocess.check_output(['git','show','HEAD:'+str(card.relative_to(repo))],cwd=repo).strip()==card.read_bytes().strip()
    assert not list(OUT.glob('*'))
    cohorts=[];members=[];summary=[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        path=ROOT/f'early_830/prefix_{tag}.npz'
        assert sha256(path.read_bytes()).hexdigest()==EXPECTED[tag]
        data=dict(np.load(path));frame=source(f'{yr}-12-31')
        axes=[frame.loc[frame.ticker==name,'date'].to_numpy('datetime64[D]') for name in data['names']]
        for start in r.STARTS[tag]:
            for k,h in enumerate(r.H):
                rows,people=r.schedule(data,axes,tag,start,k)
                cohorts.extend(rows);members.extend(people)
                status=rows[-1]['status'] if rows else 'EMPTY'
                valid=sum(a['status']=='VALID' for a in rows)
                summary.append(dict(branch=tag,start=start,h=h,attempts=len(rows),valid=valid,
                                    state=status,last_origin=rows[-1]['origin'] if rows else '',
                                    last_receipt=rows[-1]['receipt'] if rows else ''))
    assert len(summary)==18
    OUT.mkdir(exist_ok=True)
    for name,rows in [('cohorts',cohorts),('members',members),('support',summary)]:
        with (OUT/(name+'.csv')).open('xb') as f:f.write(pd.DataFrame(rows).to_csv(index=False).encode())
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
