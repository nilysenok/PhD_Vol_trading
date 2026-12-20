"""Artificial signs only. No output file from any trading trial is used."""
from copy import deepcopy
import pytest
from strict05.recheck import diag,EXPECTED,proof


def sample():
    cases=[]
    for (a,b),diffs in EXPECTED.items():
        def item(x):
            return dict(signs=[1,(x!='0')*(-1 if x.startswith('-') else 1),0,-1],
                        edge=False,diff=['1',x,'0','-1'])
        cases.append(dict(a=a,b=b,author=item(diffs[0]),independent=item(diffs[1]),
                          axes=['annual'],changed=False))
    for j in range(284):
        cases.append(dict(a='u',b=str(j),author=item('0'),independent=item('0'),axes=[],changed=False))
    return list(range(175)),cases


def test_only_matrix():
    fields,pairs=sample()
    ref=deepcopy((fields,pairs))
    proof('matrix',fields,pairs,ref,diag.PINS)
    for mode in ('cash','positive','R'):
        with pytest.raises(ValueError):
            proof(mode,fields,pairs,ref,diag.PINS)
    with pytest.raises(ValueError):
        proof('matrix',fields,pairs,ref,dict(diag.PINS,author='8'*64))


@pytest.mark.parametrize('which',['sign','unit','edge','other','missing','fields'])
def test_stop(which):
    fields,pairs=sample()
    ref=deepcopy((fields,pairs))
    if which=='sign':
        pairs[0]['author']['signs'][1]=0
    elif which=='unit':
        pairs[1]['independent']['diff'][1]='1/9007199254740992'
    elif which=='edge':
        pairs[6]['author']['edge']=True
    elif which=='other':
        pairs[7]['independent']['signs'][0]=0
        pairs[7]['axes']=['sh']
    elif which=='missing':
        pairs.pop(1)
    else:
        fields.pop()
    with pytest.raises(ValueError):
        proof('matrix',fields,pairs,ref,diag.PINS)
    with pytest.raises(ValueError):
        proof('matrix',fields,pairs,(fields,pairs),diag.PINS)
