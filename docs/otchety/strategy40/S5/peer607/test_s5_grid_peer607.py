"""Non-market integer examples. Empty and nonempty years are represented."""
import pytest
from peer607 import grid as g


def rows():
    pair=[]
    om={}
    for path in g.REQUIRED+g.ADDED:
        for p in g.PARTS:
            a,b=path
            r=dict(a=a,b=b,part=p)
            for m in ['net','X','K']:
                r[m+'_a']=r[m+'_b']=r['delta_'+m]='0'
                if m=='net':
                    continue
                r['pass_'+m]='REJECT' if path in g.REQUIRED else ''
                for grid,n in [('B4','16'),('B7','128')]:
                    for key in ('n','nmax'):
                        r[f'{m}_{grid}_{key}']=n if path in g.REQUIRED else ''
                om[a,b,p,m,'Y','2015']={'original':'0'}
            pair.append(r)
    return pair,om


def mock(n):
    first=min(g.name(k) for k in g.KEYS)
    for k in g.KEYS:
        for grid,size in [('B4',16),('B7',128)]:
            for i in range(size):
                yield dict(zip(('a','b','part','metric'),k),grid=grid,L=str(size),
                   n=str(size),nmax=str(size),mask=str(i),N='' if n is None else str(n),
                   corrected='' if n is None else str(size),holm=str(size),T='',
                   D='0',U='0',winner=first,win_U='0',win_D='0')


@pytest.mark.parametrize('count',[None,5])
def test_flat(count):
    idx,changes=g.pairs(*rows())
    assert changes==[]
    out=g.verify(mock(count),dict.fromkeys(g.KEYS,(0,)*7),idx,count)
    assert len(out)==200 and all(n==high==step for n,high,step in out.values())


@pytest.mark.parametrize('bad',[dict(holm='1.0'),dict(holm='0'),dict(winner='wrong'),dict(win_U='0.1'),
                              dict(T='0'),dict(N='1'),dict(corrected='1'),dict(n='15')])
def test_wrong_grid(bad):
    idx,_=g.pairs(*rows())
    data=list(mock(None))
    data[16].update(bad)
    with pytest.raises(AssertionError):
        g.verify(data,dict.fromkeys(g.KEYS,(0,)*7),idx,None)


def test_separate_rounding():
    data,om=rows()
    data[0].update(delta_K='1e-14')
    _,changes=g.pairs(data,om)
    assert changes==[('A','Q','R1','K',0,1,0)]
    data[0]['pass_K']='PASS'
    with pytest.raises(AssertionError):
        g.pairs(data,om)
