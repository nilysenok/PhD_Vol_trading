"""Selected warm mature binary responses; never endpoint-year current labels."""
import numpy as np
from .architecture_head_guard import ROOT
from ..review_840_A1.head_verify_io import NAMES,H,raw_teachers


def selected(arrays,lineage,raw):
    take=arrays['take'];tag=str(arrays['tag']);h=int(arrays['h']);hi=H.index(h);cut=arrays['cut']
    s=arrays['train_s'][take];v=arrays['train_v'][take];i=arrays['train_i'][take]
    assert ((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2])&(v[:,2]<cut)).all()
    keys=arrays['train_key'][take];Y=np.empty(len(take));LJ=arrays['train_LJ'][take].copy()
    for key in sorted(set(keys)):
        branch,block,hh=str(key).split('_');assert branch==tag and 'Q' in block and int(hh)==h
        pos=np.flatnonzero(keys==key);rows=take[pos];d=arrays['train_row'][rows];ii=i[pos]
        record=lineage['records'][str(key)]['civil_native']
        with np.load(ROOT/record['path'],allow_pickle=False) as archive:
            assert int(archive['h'])==h and str(archive['tag'])==tag and str(archive['block'])==block and tuple(archive['names'])==NAMES
            assert archive['end']<cut and (v[pos,2]<=archive['end']).all()
            np.testing.assert_array_equal(archive['s'][d],s[pos]);np.testing.assert_array_equal(archive['v'][d,ii],v[pos,hi])
            np.testing.assert_array_equal(archive['L_J'][d,ii],LJ[pos]);assert archive['mask19'][d,ii].all()
            signed=archive['Y'][d,ii]
        for j,k in enumerate(pos):
            target=str(v[k,hi]);name=NAMES[int(i[k])]
            assert not(name=='IRAO' and target=='2015-01-20');Y[k]=raw[target,name]
        np.testing.assert_array_equal(signed,Y[pos])
    assert np.isfinite(Y).all() and (Y>0).all() and np.isfinite(LJ).all() and (LJ>0).all()
    return Y,LJ
