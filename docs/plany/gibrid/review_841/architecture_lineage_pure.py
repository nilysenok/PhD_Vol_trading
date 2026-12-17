"""841 decoder whitelist and exact clock source fixtures, invented only."""
import numpy as np
from . import architecture_lineage as reader


def main():
    names=np.array(['PURE_'+str(i) for i in range(17)])
    s=np.array(['2015-01-05','2015-01-06'],dtype='datetime64[D]')
    v=s[:,None]+np.array([1,5,22]).astype('timedelta64[D]')
    payload=dict(names=names,train_s=s,train_v=v,train_i=np.array([0,1]),train_z=np.ones((2,3)),
        train_pathvalid=np.ones(2,bool),train_pathreason=np.zeros(2,int),train_LJ=np.ones(2),
        query_s=s,query_z=np.ones((2,17,3)),query_LJ=np.ones((2,17)),query_valid=np.ones((2,17),bool),
        query_pathreason=np.zeros((2,17),int),target_anchor=np.array('L_J_h5'))
    calls=[]
    class Source:
        def __getitem__(self,key):
            calls.append(key)
            if key not in payload:raise AssertionError('FORBIDDEN_RESPONSE_OR_UNDECLARED_FIELD')
            return payload[key]
    result=reader.native(Source(),5,np.datetime64('2015-04-01'),names)
    assert set(calls)==set(reader.FIELDS) and not any(k in calls for k in ('train_r','Y','beta','forecasts'))
    payload={'active':np.arange(17)<9};calls.clear()
    got=reader.old_active(Source());assert calls==['active'] and got.sum()==9
    payload['active']=np.ones(17,int)
    try:reader.old_active(Source())
    except AssertionError:pass
    else:raise AssertionError('untyped active accepted')
    print('PASS841 835onlywhitelist/Qactiveonly/noharrayassumption/maturity; actualreads0')


if __name__=='__main__':main()
