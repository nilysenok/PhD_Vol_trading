"""Own immutable teacher projection and precontrol from supplied arrays; no IO."""
import numpy as np
from . import head_reference as head

FIELDS=('s','i','v','x','LJ','row','key','quote_sha')


def append(library,quote,targets,masks,end,key):
    ready=quote['query_ready']
    eligible=ready & np.logical_and.reduce(masks)
    eligible &= ~np.isnat(targets).any(axis=2)
    eligible &= (quote['s'][:,None]<targets[:,:,0])
    eligible &= targets[:,:,0]<targets[:,:,1]
    eligible &= targets[:,:,1]<targets[:,:,2]
    eligible &= targets[:,:,2]<=end
    row,name=np.nonzero(eligible)
    assert np.isfinite(quote['query_x'][row,name]).all()
    library.append(dict(s=quote['s'][row].copy(),i=name.copy(),v=targets[row,name].copy(),
        x=quote['query_x'][row,name].copy(),LJ=quote['query_LJ'][row,name].copy(),row=row.copy(),
        key=np.full(len(row),key,dtype='U32'),quote_sha=quote['query_quote_sha'][row,name].copy()))


def gather(library,cut):
    if library:
        output={key:np.concatenate([row[key] for row in library]) for key in FIELDS}
    else:
        output=dict(s=np.empty(0,dtype='datetime64[D]'),i=np.empty(0,int),
            v=np.empty((0,3),dtype='datetime64[D]'),x=np.empty((0,3)),LJ=np.empty(0),
            row=np.empty(0,int),key=np.empty(0,dtype='U32'),quote_sha=np.empty(0,dtype='U64'))
    assert len(set(zip(output['s'].tolist(),output['i'].tolist())))==len(output['s'])
    assert (output['v'][:,2]<cut).all()
    return {'train_'+key:value for key,value in output.items()}


def potential(arrays):
    i,s,x=[arrays['train_'+key] for key in ('i','s','x')]
    counts=np.bincount(i,minlength=17);active=np.flatnonzero(counts>=22)
    support=np.zeros((17,3),int)
    for name in active:
        q=arrays['query_x'][arrays['query_ready'][:,name],name]
        support[name]=len(q),sum(abs(q[:,1])>1e-12),sum(abs(q[:,2])>1e-12)
    out=dict(active=active,teacher_counts=counts,query_support=support,
             potential=False,rank=np.zeros(2,int),tau=np.nan,reference=np.nan,head_policy=np.array('COLD_LJ'))
    if len(active)<9:return out
    specs=[head.design(i,s,x,rule) for rule in ('C','H','S')]
    rank=head.rank(*specs)
    assert np.isfinite(rank['reference']) and rank['reference']>0
    out.update(head_policy=np.array('FULL' if rank['passed'] else 'C_ONLY'),rank=rank['ranks'],tau=rank['tau'],reference=rank['reference'],D=specs[0]['D'],
        full_spectrum=rank['full_spectrum'],residual_H=rank['residuals'][0],residual_S=rank['residuals'][1],
        nuisance_C=rank['nuisance'][0],nuisance_H=rank['nuisance'][1])
    out['potential']=bool(rank['passed'] and sum((support[active]>=22).all(axis=1))>=9)
    return out
