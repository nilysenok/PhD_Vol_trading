"""Synthetic C131 position tables sharing their first block across schemas."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_c131_storage_check import Writer, exact, ordinary, sample, setup


def frame(kind,seed):
    data = sample(seed)
    dtype = 'float32' if kind=='dtype' else 'float64'
    name = 'metric_other' if kind=='column' else 'metric'
    data.insert(1,name,np.arange(len(data),dtype=dtype))
    return data


@pytest.mark.parametrize('kind',['column','dtype'])
@pytest.mark.parametrize('reject',[False,True])
def test_first_matching_schema(tmp_path,kind,reject):
    budget,root,fake = setup(tmp_path)
    writer = Writer(root,budget,clone=fake.clone)
    if reject:
        fake.fault = 'decline'
    saved = []
    digests = set()
    for i,schema in enumerate(('base',kind,'base',kind,'base',kind)):
        data = frame(schema,i)
        raw = ordinary(data,True)
        assert len(raw)>65536
        digests.add(sha256(raw[:65536]).hexdigest())
        assert len(digests)==1
        folder = root/str(i)
        budget.mkdir(folder)
        path = folder/'positions.parquet'
        record = writer.write(data,path)
        assert record['sha256']==sha256(raw).hexdigest()
        assert path.read_bytes()==raw
        saved.append((path,record,data))
    assert fake.clones==[(saved[i%2][0],saved[i][0]) for i in range(2,6)]
    assert writer.copies==(0 if reject else 4)
    assert len({path.stat().st_ino for path,_,_ in saved})==6
    for path,record,data in saved:
        exact(root,path,record,data)
