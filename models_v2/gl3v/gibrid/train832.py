"""K835 ordinary training after independently verified support; no evaluation."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from .screen591 import ROOT
from . import fit830

OUT=ROOT/'early_832'
RULES=('O832','D832','P832','C832','S832')


def inputs(tag,yr):
    data=dict(np.load(ROOT/f'early_830/prefix_{tag}.npz'))
    s=data['s'];f=np.repeat(data['b'][:,:,None],3,axis=2)
    blocks=np.array([str(yr) if pd.Timestamp(d).year==yr else str(pd.Period(d,freq='Q')) for d in s])
    for block in pd.unique(blocks):
        if block.startswith('2014'):continue
        for j,h in enumerate((1,5,22)):
            old=np.load(ROOT/f'early_828/evaluate_{tag}_{block}_{h}.npz')
            at=np.searchsorted(s,old['s']);np.testing.assert_array_equal(s[at],old['s'])
            np.testing.assert_array_equal(s[blocks==block],old['s'])
            assert old['L_J'].shape==(len(old['s']),17)
            f[at,:,j]=old['L_J']
    assert np.isfinite(f).all() and (f>0).all()
    assert f.shape==(*data['b'].shape,3)
    ratio=data['b'][:,:,None]/f
    assert np.isfinite(ratio).all() and (ratio>0).all()
    return data,f,blocks,ratio


def features(data,ratio,h):
    assert ratio.shape==(*data['b'].shape,3)
    ratio=ratio[:,:,h]
    b=np.tanh((data['mhat'][:,h,None]*data['uhat'][:,:,h]-1)*ratio)
    c=np.tanh(data['chat'][:,:,h]*ratio)
    d=np.tanh((data['dhat'][:,:,h]-1)*ratio)
    zero=np.zeros_like(c)
    return {rule:np.concatenate((data['z'],a[:,:,None],v[:,:,None]),axis=2)
            for rule,a,v in zip(RULES,[zero,d,b,b,zero],[zero,zero,zero,c,c])}


def main():
    # The source support preflight also requires an empty directory; verify its
    # immutable card/branch checks here without resetting or replacing outputs.
    import subprocess
    repo=ROOT.parents[2];card=ROOT/'kartochki/K835_krug832.md'
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=repo).strip()==b'gl3-v-gibrid'
    assert subprocess.check_output(['git','show','HEAD:'+str(card.relative_to(repo))],cwd=repo).strip()==card.read_bytes().strip()
    validation=json.loads((ROOT/'review_832/support_validation.json').read_text())
    assert validation['passed'] and validation['horizon_contract_passed']
    assert pd.read_csv(OUT/'gate.csv').passed.eq(1).all()
    target=OUT/'training';target.mkdir(exist_ok=True)
    assert not list(target.glob('*'))
    summary=[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        data,f,blocks,ratio=inputs(tag,yr)
        for block in pd.unique(blocks):
            if block.startswith('2014'):continue
            cut=np.datetime64(pd.Period(block,freq='Y' if block==str(yr) else 'Q').start_time,'D')
            past=data['complete']&(data['maturity']<cut)&(data['s']<cut)&(data['s']>=np.datetime64('2015-01-01'))
            mask=past[:,None]&data['ok']
            days,i=np.where(mask)
            assert (data['v'][mask]<cut).all()
            for h,k in enumerate((1,5,22)):
                design=features(data,ratio,h)
                r=data['y'][:,:,h][mask]/f[:,:,h][mask]
                for rule,x in design.items():
                    beta,stats=fit830.fit(x[mask],i,r)
                    path=target/f'{tag}_{block}_{k}_{rule}.npz'
                    with path.open('xb') as file:
                        np.savez_compressed(file,x=x[mask],i=i,r=r,beta=beta,s=data['s'][days],v=data['v'][mask],cut=cut,anchor=f[:,:,h][mask],y=data['y'][:,:,h][mask],origin_block=blocks[days],horizon=k)
                    summary.extend(dict(branch=tag,block=block,h=k,rule=rule,**row) for row in stats)
                    print(path.name,flush=True)
    pd.DataFrame(summary).to_csv(OUT/'training.csv',index=False)


if __name__=='__main__':main()
