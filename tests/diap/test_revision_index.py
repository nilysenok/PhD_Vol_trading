import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))


def test_synthetic():
    from revision_index_author import HEADER,MASK,parse,unique,sources
    import io,re
    h=','.join(HEADER)+'\n'
    assert parse(io.StringIO('x\n')) is None
    assert parse(io.StringIO(h+'1,x,0,,,1,2,3\n2,x,0,,,1,,3\n3,x,0,,,nan,2,3\n'))==[3,1]
    for test in [lambda:parse(io.StringIO(h+'1,x,0\n')),lambda:unique([('x',1),('x',2)])]:
     try:test()
     except ValueError:pass
     else:raise AssertionError
    assert len(list(sources()))==19
    assert re.fullmatch(MASK,'prosmotry_c99_grid_S5.csv') and not re.fullmatch(MASK,'prosmotry_proverki.csv')


def test_quarantine():
    from revision_index_author02 import HEADER,parse
    import io
    records = io.StringIO(','.join(HEADER)+'\n1,x,0,,,1,2,3\n\n2,x,0\n3,x,0,,,1,2,3,z\n')
    bad = []
    assert parse(records,bad=bad)==[3,1]
    assert bad==[[4,3],[5,9]]
