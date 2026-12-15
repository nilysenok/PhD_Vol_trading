"""Lossless secondary export of the exact R14 §18 weights from frozen labels."""
from fractions import Fraction
from collections import Counter
from verify import rows,key,dump,OUT,sha
def export():
    assert not (OUT/'weights.csv.gz').exists()
    data=list(rows('labels'))
    n=Counter(key(row)[:4] for row in data if row['status']=='ok')
    assert len(n)==17*18 and len(set(map(key,data)))==len(data)
    sums=Counter()
    snapshot=[]
    for row in data:
        w=Fraction(1,17*n[key(row)[:4]]) if row['status']=='ok' else Fraction(0)
        sums[key(row)[:4]]+=w
        snapshot.append(dict(**{k:row[k] for k in ('branch','block','h','ticker','date')},
                             num=w.numerator,den=w.denominator))
    assert set(sums.values())=={Fraction(1,17)}
    dump(OUT,'weights',snapshot)
    print('PASS',len(n),len(data),sha((OUT/'weights.csv.gz').read_bytes()))
if __name__=='__main__':export()
