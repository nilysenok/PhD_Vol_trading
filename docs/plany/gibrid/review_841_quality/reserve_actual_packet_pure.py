"""Whitelisted future loader tests using in-memory invented NPZ bodies."""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from unittest.mock import patch
import numpy as np
from . import reserve_actual_inputs as I,reserve_actual_tables as T,reserve_reference as R

def check():
    root=Path('/never_actual_source');key='full_2016_5';n=np.array([str(i) for i in range(17)]);s=np.array(['2016-01-05','2016-01-06'],dtype='datetime64[D]');y=np.full((2,17),1.3);lj=np.full((2,17),1.04)
    allf={r:np.full((2,17),1.+j/100) for j,r in enumerate(R.RULES)}
    packets={'legacy':dict(s=s,names=n,y=y,**{r:allf[r] for r in R.RULES[:7]}),'native':dict(tag=np.array('full'),block=np.array('2016'),h=np.array(5),s=s,names=n,Y=y,L_J=lj,v=np.broadcast_to(s[:,None]+5,(2,17)),end=np.datetime64('2016-12-31'))}
    common=dict(query_s=s,names=n,query_LJ=lj)
    packets['835']=dict(**common,target_anchor=np.array('L_J_h5'),forecasts=np.array([allf['B'],allf['F835'],allf['B'],allf['B']]))
    packets['837']=dict(**common,forecasts=np.array([allf['B'],allf['B'],allf['V837'],allf['B']]))
    packets['838']=dict(**common,forecasts=np.array([allf[r] for r in ('N838','A838','V838','K838')]))
    packets['839']=dict(**common,forecasts=np.array([allf[r] for r in ('V838','I839','S839','K839')]))
    for no,rules in [('840',R.RULES[16:20]),('841',R.RULES[20:])]:packets[no]=dict(s=s,names=n,query_LJ=lj,h=np.array(5),tag=np.array('full'),block=np.array('2016'),end=np.datetime64('2016-12-31'),rules=np.array(rules),forecasts=np.array([allf[r] for r in rules]))
    paths={label:('early_841_heads/'+key+'.npz' if label=='841' else label+'.npz') for label in packets}
    def scenario(mutation=None,corrupt=False):
        data={k:dict(v) for k,v in packets.items()}
        if mutation:data[mutation[0]][mutation[1]]=mutation[2]
        bodies={}
        for label,values in data.items():
            stream=BytesIO();np.savez_compressed(stream,**values);bodies[root/paths[label]]=stream.getvalue()
        rows={label:dict(path=paths[label],sha256=sha256(bodies[root/paths[label]]).hexdigest()) for label in packets}
        refs={label:rows[label] for label in ('legacy','835','837','838','839','840')}
        exposure=dict(labels_sha256=T.value_hash(y),rules=list(R.RULES[:20]),forecasts_sha256={r:T.value_hash(allf[r]) for r in R.RULES[:20]})
        with patch.object(Path,'read_bytes',lambda p:b'corrupt' if corrupt else bodies[p]):
            return I.load(root,key,refs,dict(file=key+'.npz',sha256=rows['841']['sha256']),rows['native'],exposure)
    assert tuple(scenario()[3])==R.RULES;count=0
    for mutation in [('native','h',np.array(1)),('native','v',np.broadcast_to(s[:,None],(2,17))),('native','Y',y+1),('841','h',np.array(22)),('841','s',s[::-1]),('840','rules',np.array(['WRONG']*4))]:
        try:scenario(mutation)
        except (ValueError,AssertionError):count+=1
        else:raise AssertionError('bad packet identity accepted')
    with patch.object(I.np,'load',side_effect=AssertionError('decoder before loaded SHA')):
        try:scenario(corrupt=True)
        except ValueError:pass
        else:raise AssertionError('corrupt body decoded')
    return dict(passed=True,invented_NPZ_only=True,negative_packet_cases=count,loaded_bytes_SHA_before_decoder=True,actual_arrays=0)
if __name__=='__main__':print(check())
