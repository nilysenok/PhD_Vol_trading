"""Own head teacher/date/anchor IO fixtures; temporary invented content only."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
from . import head_verify_io as io


def main():
    s=np.array(['2015-01-05','2015-01-06'],dtype='datetime64[D]')
    v=np.array([['2015-01-06','2015-01-12','2015-02-05'],['2015-01-07','2015-01-13','2015-02-06']],dtype='datetime64[D]')
    arrays=dict(h=np.array(5),tag=np.array('full'),cut=np.datetime64('2015-04-01'),train_s=s,
        train_v=v,train_i=np.array([0,1]),train_row=np.array([0,1]),train_LJ=np.array([1.,2.]),
        train_key=np.array(['full_2015Q1_5']*2))
    Y=np.full((2,17),np.nan);Y[0,0]=1.1;Y[1,1]=1.2
    LJ=np.ones((2,17));LJ[1,1]=2.
    vv=np.full((2,17),np.datetime64('NaT','D'));vv[0,0]=v[0,1];vv[1,1]=v[1,1]
    data=dict(h=np.array(5),tag=np.array('full'),block=np.array('2015Q1'),end=np.datetime64('2015-03-31'),
        s=s,v=vv,L_J=LJ,Y=Y,mask19=np.ones((2,17),bool))
    reads=[]
    class Fixture:
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def __getitem__(self,key):reads.append(key);return data[key]
    raw={('2015-01-12',io.NAMES[0]):1.1,('2015-01-13',io.NAMES[1]):1.2}
    records={'full_2015Q1_5':dict(file='ARTIFICIAL.npz')}
    with patch.object(np,'load',return_value=Fixture()):
        ratio,y,lj=io.responses(arrays,np.array([0,1]),raw,records)
        np.testing.assert_array_equal(ratio,np.array([1.1,.6]));np.testing.assert_array_equal(y,[1.1,1.2])
        data['h']=np.array(1)
        try:io.responses(arrays,np.array([0,1]),raw,records)
        except AssertionError:pass
        else:raise AssertionError('wrong-h accepted')
        data['h']=np.array(5)
    assert 'Y' in reads and set(reads)<=set(data)
    calls=[]
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2015-01-12']),ticker=[io.NAMES[0]],rv=[1.1]))
    def fake(*args,**kwargs):calls.append(kwargs);return frame
    with patch.object(pd,'read_parquet',side_effect=fake):
        assert io.raw_teachers('ARTIFICIAL','full')=={('2015-01-12',io.NAMES[0]):1.1}
        io.raw_teachers('ARTIFICIAL','T2019')
    assert calls[0]['columns']==['date','ticker','rv'] and calls[0]['filters'][-1][-1]==pd.Timestamp('2016-01-01')
    assert calls[1]['filters'][-1][-1]==pd.Timestamp('2018-01-01')
    with TemporaryDirectory() as name:
        root=Path(name);days=np.arange(np.datetime64('2015-01-01'),np.datetime64('2017-01-01'))
        path=root/'full_civil_issues.jsonl'
        with path.open('w') as stream:
            for day in days:
                for h in io.H:
                    for stock in io.NAMES:
                        stream.write(json.dumps(dict(request=dict(branch='full',origin=str(day),h=h,name=stock),
                            status='OK',denominator_hex=float(1.).hex()))+'\n')
        native=dict(branches=[dict(branch='full',endpoint='2016-12-31',append_log_sha256='ARTIFICIAL')])
        with patch.object(io,'NATIVE',root):
            axis,values,sha=io.anchors(native,'full')
        np.testing.assert_array_equal(axis,days);assert values.shape==(3,len(days),17) and (values==1.).all()
    print('PASS own HEAD rawwarm/hjoin/noouterfilter/completecivilanchors; historical0')


if __name__=='__main__':main()
