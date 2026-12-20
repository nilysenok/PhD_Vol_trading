import pytest
from peer606.matrix02 import DIRECTORY, confirm, digest, packed


def sample():
    return [dict(event='START',calls=0,pins={'p':'0'},scope=dict(folder=DIRECTORY.name)),
            dict(event='STOP',calls=0,detail="('bool', 'PASS')")]


@pytest.mark.parametrize('bad',['event','calls','detail','pins','folder','sha'])
def test_stop_bound(bad):
    a,b=sample()
    journal=packed(a)+packed(b)
    expected=digest(journal)
    confirm(journal,expected,{'p':'0'})
    if bad=='event':
        b['event']='SUCCESS'
    if bad=='calls':
        a['calls']=1
    if bad=='detail':
        b['detail']='another stop'
    if bad=='pins':
        a['pins']={}
    if bad=='folder':
        a['scope']['folder']='other'
    raw=packed(a)+packed(b)
    with pytest.raises(ValueError):
        confirm(raw,digest(raw) if bad!='sha' else '0'*64,{'p':'0'})


def test_side_difference():
    from peer606.matrix02 import sides
    rows=[dict(a='B',b='Q',part='R1',metric=k,change='False',axis='Y',active='True',
               effect='-1e-19') for k in ('X','K') for _ in range(4)]
    p=dict(a='B',b='Q',part='R1',X_a='1',X_b='1',K_a='1',K_b='1',delta_X='0',delta_K='1e-17')
    outcome=sides({'pairs':[p],'omissions':rows})
    assert len(outcome)==2 and outcome[1][4]<0 and outcome[1][5]==0 and outcome[1][6]>0
