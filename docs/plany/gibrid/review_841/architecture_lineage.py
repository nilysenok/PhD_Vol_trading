"""Strict metadata/field readers for future841 guard; no entry or file opening."""
import numpy as np

FIELDS=('names','train_s','train_v','train_i','train_z','train_pathvalid','train_pathreason',
        'train_LJ','query_s','query_z','query_LJ','query_valid','query_pathreason','target_anchor')


def native(archive,h,cut,names):
    # The caller must bind/verify the exact54 whole-file identities first.
    output={key:archive[key].copy() for key in FIELDS}
    assert tuple(output['names'])==tuple(names) and str(output['target_anchor'])==f'L_J_h{h}'
    s,v,i=output['train_s'],output['train_v'],output['train_i']
    assert v.shape==(len(s),3) and i.shape==s.shape and output['train_z'].shape==(len(s),3)
    assert np.isfinite(output['train_z']).all()
    assert (s<v[:,0]).all() and (v[:,0]<v[:,1]).all() and (v[:,1]<v[:,2]).all() and (v[:,2]<cut).all()
    assert len(set(zip(s.astype(str),i.tolist())))==len(s)
    assert np.isfinite(output['train_LJ']).all() and (output['train_LJ']>0).all()
    return output


def old_active(archive):
    # Never inspect r/beta/Y or infer this from future query_valid.any().
    value=archive['active'].copy()
    assert value.dtype==bool and value.shape==(17,)
    return value
