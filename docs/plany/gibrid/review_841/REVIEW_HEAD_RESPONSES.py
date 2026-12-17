"""Independent selected historical-response sentinels. Invented arrays only."""
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import options_head_io841 as io


def rejected(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('EXPECTED_RESPONSE_STOP')


def check():
    total=0
    for h in (1,5,22):
        hi=io.H.index(h);key=f'full_2015Q1_{h}';s=np.array(['2015-02-02','2015-02-03'],dtype='datetime64[D]')
        v=np.array([['2015-02-04','2015-02-10','2015-03-10'],['2015-02-05','2015-02-11','2015-03-11']],dtype='datetime64[D]')
        parent=np.full((2,17),float(h*10));y=2*parent;y[1]=np.nan
        raw=dict(names=np.array(io.NAMES),s=s,v=np.broadcast_to(v[:,hi,None],(2,17)).copy(),L_J=parent,Y=y,
            mask19=np.ones((2,17),bool),end=np.datetime64('2015-03-31'),h=np.array(h),tag=np.array('full'),block=np.array('2015Q1'))
        a=dict(tag=np.array('full'),h=np.array(h),cut=np.datetime64('2015-04-01'),train_s=s,train_v=v,
            train_i=np.array([4,8]),train_key=np.array([key,key]),train_row=np.array([0,1]),train_LJ=np.full(2,h*10.))
        lineage={'records':{key:{'civil_native':{'path':'invented.npz','sha256':'same'}}}}
        calls=[]
        class Data:
            def __enter__(self):return self
            def __exit__(self,*_):return False
            def __getitem__(self,k):calls.append(k);assert k in raw;return raw[k]
        with patch.object(io,'opaque',return_value='same'),patch.object(io.np,'load',return_value=Data()):
            value=io.responses(a,np.array([0]),lineage)
            assert set(value)=={'Y','LJ'} and value['Y'].tolist()==[h*20.] and value['LJ'].tolist()==[h*10.]
            for field,bad in (('h',np.array(99)),('end',a['cut']),('mask19',np.zeros((2,17),bool))):
                saved=raw[field];raw[field]=bad;calls.clear()
                rejected(lambda:io.responses(a,np.array([0]),lineage));assert 'Y' not in calls
                raw[field]=saved
            saved=raw['v'];raw['v']=saved+np.timedelta64(1,'D');calls.clear()
            rejected(lambda:io.responses(a,np.array([0]),lineage));assert 'Y' not in calls;raw['v']=saved
            wrong=dict(a,train_key=np.array([f'full_2016_{h}']*2));calls.clear()
            rejected(lambda:io.responses(wrong,np.array([0]),lineage));assert not calls
            badv=v.copy();badv[:,2]=a['cut'];calls.clear()
            rejected(lambda:io.responses(dict(a,train_v=badv),np.array([0]),lineage));assert not calls
            raw['Y'][0,4]=0;rejected(lambda:io.responses(a,np.array([0]),lineage));raw['Y'][0,4]=h*20.
        total+=1
    return total
