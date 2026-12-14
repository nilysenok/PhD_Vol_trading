import sys
import pytest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_neighbors_author import changed,close


def test_tie():
    ctr = {'a':[[1.,0.,0.,0.]]}
    assert not changed(ctr,{'n':ctr['a']},{'n':ctr['a']})
    assert changed(ctr,{'n':ctr['a']},{'n':[[1.+1e-14,0.,0.,0.]]})==[['n','a',0,0,1]]
    with pytest.raises(ValueError):
        close({'R1':.1},{'R1':.9})
