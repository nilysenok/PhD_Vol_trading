"""Own841 upstream audit; only field-whitelisted canonical input decoding."""
from pathlib import Path
import numpy as np
import pandas as pd
from . import architecture_lineage as reader,architecture_native as replay
from .architecture_input_guard import ROOT

H=(1,5,22)


def paths(frame,names,axis):
    valid=np.zeros((len(axis),17),bool);reason=np.ones(valid.shape,np.int8)
    for i,name in enumerate(names):
        rows=frame[frame.ticker==name].sort_values('date');d=rows.date.to_numpy('datetime64[D]');q=rows.rv.to_numpy(float)
        for t,s in enumerate(axis):
            end=np.searchsorted(d,s,side='left')
            if end<22:continue
            v=q[end-22:end];days=d[end-22:end];assert (days<s).all()
            if not np.isfinite(v).all():reason[t,i]=2
            elif not (v>0).all():reason[t,i]=3
            elif name=='IRAO' and np.datetime64('2015-01-20') in days:reason[t,i]=4
            else:valid[t,i]=True;reason[t,i]=0
    return valid,reason


def load(lineage,key,cut,names):
    record=lineage['records'][key];h=int(key.split('_')[2])
    with np.load(ROOT/record['native835']['path'],allow_pickle=False) as archive:
        data=reader.native(archive,h,cut,names)
    with np.load(ROOT/record['legacy_private_active']['path'],allow_pickle=False) as archive:
        data['old_active']=reader.old_active(archive)
    with np.load(ROOT/record['civil_native']['path'],allow_pickle=False) as archive:
        assert int(archive['h'])==h and str(archive['tag'])==key.split('_')[0] and str(archive['block'])==key.split('_')[1]
        np.testing.assert_array_equal(archive['s'],data['query_s'])
        np.testing.assert_array_equal(archive['L_J'],data['query_LJ'])
    return data


def geometry(frame,names,old,civil):
    first=old[0]
    for row in old[1:]:
        for name in ('names','train_s','train_v','train_i','train_z','train_pathvalid','query_s'):
            np.testing.assert_array_equal(row[name],first[name])
    s,i=first['train_s'],first['train_i'];raw=np.empty((0,25))
    if len(s):
        unique=np.unique(s);features,codes=replay.raw_features(frame,names,unique)
        at=np.searchsorted(unique,s);raw=features[at,i]
        assert (codes[at,i,30]==1).all()
        pv,pr=paths(frame,names,unique)
        np.testing.assert_array_equal(pv[at,i],first['train_pathvalid'])
        np.testing.assert_array_equal(pr[at,i],first['train_pathreason'])
    current,codes=replay.raw_features(frame,names,civil);raw_ok=codes[:,:,30]==1
    # The canonical unsupervised replay uses all native rows before pair filtering.
    fitted,z,unused=replay.replay(s,first['train_v'],i,raw,current,raw_ok,first['old_active'],np.datetime64(pd.Period(str(civil[0]),freq='Q').start_time,'D'))
    np.testing.assert_allclose(fitted,first['train_z'],atol=1e-10,rtol=0.)
    path,reason=paths(frame,names,civil);at=np.searchsorted(civil,first['query_s'])
    np.testing.assert_array_equal(civil[at],first['query_s'])
    for row in old:
        np.testing.assert_allclose(z[at],row['query_z'],atol=1e-10,rtol=0.)
        np.testing.assert_array_equal(reason[at],row['query_pathreason'])
        np.testing.assert_array_equal(path[at]&raw_ok[at]&row['old_active'],row['query_valid'])
    return dict(z=z,raw_ok=raw_ok,path=path,reason=reason),at


def references(frame,old,h,tag,lineage,names):
    s,v,i=old['train_s'],old['train_v'],old['train_i'];keys=np.empty(len(s),dtype='U32');row=np.empty(len(s),int)
    for n,day in enumerate(s):keys[n]=f'{tag}_{pd.Period(str(day),freq="Q")}_{h}'
    axes={name:frame[frame.ticker==name].date.to_numpy('datetime64[D]') for name in names}
    for key in sorted(set(keys)):
        at=np.flatnonzero(keys==key)
        with np.load(ROOT/lineage['records'][str(key)]['civil_native']['path'],allow_pickle=False) as a:
            pos=np.searchsorted(a['s'],s[at]);np.testing.assert_array_equal(a['s'][pos],s[at])
            assert (v[at,2]<=a['end']).all()
            np.testing.assert_array_equal(a['v'][pos,i[at]],v[at,H.index(h)])
            np.testing.assert_array_equal(a['L_J'][pos,i[at]],old['train_LJ'][at]);row[at]=pos
        for n in at:
            axis=axes[names[int(i[n])]];start=np.searchsorted(axis,s[n],side='left')
            assert start<len(axis) and axis[start]==s[n]
            for hi,hh in enumerate(H):assert start+hh<len(axis) and axis[start+hh]==v[n,hi]
    return keys,row
