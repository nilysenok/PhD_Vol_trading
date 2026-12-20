"""Rebuild signed DEV54 inputs once per independent run. No final-sample data paths."""
from pathlib import Path
import json
import sys
import numpy as np
from ..waves_1134 import issue,third,sixth,sync
from ..waves_1134.runner import score,io,ref,require,source
from ..waves_884.experiment import schedule,compare

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'waves_1134'
N=tuple(score.CONTROLS)
ROOT=OLD/'results10/RECEIPT.json'


def read(path):
    return json.loads(path.read_text())


def input_bank():
    source.preflight()
    packets,locks,details,entries=third.release()
    assert locks==read(OLD/'results3/LOCK.json') and details==read(OLD/'results3/TRAIN.json')
    signals,info=sync.material()
    assert info==read(OLD/'SUPPORT.json')
    coefs=read(OLD/'results7/TRAIN.json')
    stamp=read(OLD/'results7/LOCK.json')
    output={}
    for key,(x,y,v,prog,alt) in packets.items():
        rv,keys,s,yy,vv,h=entries[key]
        issue.alignment(*entries[key])
        meta=schedule()[key]
        source.clock(meta,s,y,v)
        C,F,d=sixth.past(signals[meta['tag']],s.astype(int))
        sync.check(C,F)
        assert np.all(d<s.astype(int)) and meta['h']==h
        bank=dict(x)
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as src:
            bank.update(dict(zip(src['rules'],src['forecasts'])))
        assert all(io.values_hash(bank[q])==io.values_hash(x[q]) for q in x)
        V=np.stack([bank[name] for name in N])
        assert N[11]=='V838' and list(N)==coefs[key]['controls']
        coef=coefs[key]['coef'][11][0]
        K=prog[47]
        D=alt[47]
        J=K*np.exp(coef*np.log(V[11]/K))
        B=D*np.exp(coef*np.log(V[11]/D))
        compare(J,B,key)
        assert io.values_hash(K)==locks[key]['forecasts']['1281']
        assert io.values_hash(J)==stamp[key]['forecasts']['1445']
        assert io.values_hash(y)==stamp[key]['labels']
        assert np.isfinite(V).all() and (V>0).all()
        output[key]=dict(V=V,K=K,J=J,K2=D,J2=B,C=C,F=F,s=s,y=y,v=v,book=x['B'])
    return output


def serialize(directory):
    directory.mkdir(exist_ok=False,mode=0o700)
    bank=input_bank()
    hashes={}
    for key,fields in bank.items():
        file=directory/(key+'.npz')
        np.savez(file,**fields)
        hashes[key]=ref.digest(file)
    ref.store(directory/'seal.json',hashes)
    print('PASS 54 verified clocks / all 25 controls / independent K and 1445',flush=True)


def restore(directory):
    hashes=read(directory/'seal.json')
    assert hashes==read(HERE/'SEAL.json') and set(hashes)==set(schedule())
    out={}
    for key in schedule():
        path=directory/(key+'.npz')
        assert ref.digest(path)==hashes[key]
        with np.load(path,allow_pickle=False) as pack:
            item={k:pack[k] for k in pack.files}
        for arr in item.values():
            arr.setflags(write=False)
        out[key]=item
    return out


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('Provide a fresh private cache directory')
    serialize(Path(sys.argv[1]))
