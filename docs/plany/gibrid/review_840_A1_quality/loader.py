"""Synthetic loader identity tests with np.load fully replaced."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import a1_quality_io840 as P

class Packet(dict):
    @property
    def files(self):return list(self)
    def __enter__(self):return self
    def __exit__(self,*args):return False

def check():
    cases=0
    for h in (1,5,22):
        key=f'full_2016_{h}';axis=np.array(['2016-01-05','2016-01-06'],dtype='datetime64[D]')
        names=np.array([str(i) for i in range(17)]);lj=np.full((2,17),float(h));y=np.full((2,17),float(h)+1)
        common=dict(query_s=axis,query_LJ=lj,names=names,h=np.array(h))
        packets={};reference={}
        legacy=Packet(names=names,s=axis,y=y,**{r:lj.copy() for r in ('B','XP','T0','C_J','L_J','D','R')})
        packets['legacy']=legacy;reference['legacy']={'path':'legacy'}
        for number in ('835','837','838','839'):
            packets[number]=Packet(**common,forecasts=np.stack([lj]*4));reference[number]={'path':number}
        packets['835']['target_anchor']=np.array(f'L_J_h{h}')
        packets['native']=Packet(h=np.array(h),tag=np.array('full'),block=np.array('2016'),s=axis,names=names,Y=y,L_J=lj,v=np.broadcast_to(axis[:,None]+np.timedelta64(h,'D'),(2,17)),end=np.datetime64('2016-12-31'))
        packets['head']=Packet(h=np.array(h),tag=np.array('full'),block=np.array('2016'),s=axis,names=names,query_LJ=lj,rules=np.array(['C840','H840','S840','K840']),forecasts=np.stack([lj]*4))
        def load(path,**kwargs):
            name=path.name
            return packets['native' if path.parent==P.NATIVE else 'head' if name==key+'.npz' else name]
        with patch.object(P.np,'load',load):
            got=P.load(key,reference,{'file':key+'.npz'});assert len(got[3])==20
            np.testing.assert_array_equal(got[2],y)
            for field,value in [('h',np.array(1 if h!=1 else 5)),('s',axis[::-1]),('names',names[::-1]),('Y',y+1),('L_J',lj+1),('v',np.broadcast_to(axis[:,None],(2,17))),('end',np.datetime64('2015-12-31'))]:
                original=packets['native'][field];packets['native'][field]=value
                try:P.load(key,reference,{'file':key+'.npz'})
                except (ValueError,AssertionError):cases+=1
                else:raise AssertionError('bad native identity accepted:'+field)
                finally:packets['native'][field]=original
    return dict(passed=True,synthetic_horizons=3,identity_mutations=cases,np_load_replaced=True,currentY_reads=0,reference_artifact_reads=0)
if __name__=='__main__':print(check())
