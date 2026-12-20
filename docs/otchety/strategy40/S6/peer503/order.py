"""Finite witness check on the five classes in the draft S5-03."""
from collections import Counter
from itertools import product, permutations

LEVEL={"D":97,"L":99,"Z":100,"M":101,"H":102.5}


def classes(tape,peak=102.5):
    assert len(tape)==5 and peak>=max(tape)
    idx={}
    for i,c in enumerate(tape,4):
        k="D" if c<98 else "L" if c<100 else "Z" if c==100 else "M" if c<=102 else "H"
        idx[k]=i
    result=[]
    for label,x,y in zip("ABC","LHD","MLL"):
        step="."
        if x in idx and y in idx and (label!="C" or peak<103):
            step=label if idx[x]<idx[y] else label.lower()
        result.append(step)
    return "".join(result)


def audit():
    freq=Counter(classes(tape) for tape in product(LEVEL.values(),repeat=5))
    assert sum(freq.values())==3125 and freq["..."]==1055 and freq["ABC"]==30
    for i in range(3):
        for fn in (str.isupper,str.islower):
            assert sum(v for k,v in freq.items() if fn(k[i]))==660
    words=list(product(LEVEL,repeat=5))
    for a,b in zip("LHD","MLL"):
        subset=[w for w in words if a in w and b in w]
        assert len(subset)==1320
        assert sum((w.index(a)<w.index(b))==(w[::-1].index(a)<w[::-1].index(b))
                   for w in subset)==284
    x=(97,102.5,99,101,100)
    assert classes(x)=="ABC" and classes(x,103)=="AB."
    assert classes((100,99,100,101,98))=="a.."
    assert classes((100,99,100,102,100))=="A.."
    assert classes((100,97,102.5,101,100))=="..."
    counts=Counter(classes(tape) for tape in permutations(x))
    assert len(counts)==8 and sum(counts.values())==120
    return counts


if __name__=="__main__":
    print(audit())
