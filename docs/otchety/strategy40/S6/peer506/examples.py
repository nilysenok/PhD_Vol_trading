"""Static re-evaluation of the seventeen published examples without a strategy call."""
from collections import Counter
from fractions import Fraction as Q
import hashlib
import itertools
from pathlib import Path
import subprocess

SHA=("2338188bf996298e72bd9c9f9424496fe7e45f530116775571a5c3befa88ba2b",
     "8e12518b54e0226a0f254600d2182d1fc062b0dd2e053c69f16347b2d387d3bb",
     "13828450dece3a02340c1047f29955c7688b2ba52dd878636747ee45d4456800")
ROOT=Path(__file__).resolve().parents[5]
BASE="7d93230d7:docs/otchety/strategy40/S5/"
U,L,H,P,V=map(Q,("100","99.5","100.25","99.75","100.5"))


def read():
    result=[]
    for stem,pin in zip(["CARD","CONTRAST","POWER"],SHA):
        raw=subprocess.check_output(["git","show",BASE+stem+"06.md"],cwd=ROOT)
        assert hashlib.sha256(raw).hexdigest()==pin
        result.append(raw.decode())
    return result


def group(z):
    return int(z>10)+int(z>50)


def example(i,o):
    c1=Q("99.875" if i==5 else "99.625")
    c6=P if i==4 else Q("99.875")
    c10={10:Q("100.125"),15:U}.get(i,Q("99.875"))
    z=Q("100.375" if i in (2,9,16) else "100.5" if i==14 else "100.625")
    q=z>V
    f=c1<=P<c6
    ga=o>H
    gb=o<P
    gc=L<o<U
    ta=q and z>H
    tb=q and z>P
    tc=q and c10<=U<z
    ah=ta and o>U
    by=tb and gb
    a,b,c=ta and ga,by and f,tc and gc
    g=group(10000*abs(o/P-1))
    d=group(10000*(z/V-1)) if q else None
    # In these examples both endpoints for each G or local probe are supplied
    # at common prices, high/low boundaries and units.
    rows=dict(A_T=(ta,d),A_H=(ah and H>U,d),A_G=(ga,g),B_Y=(by,g,d),
              B_F=(by and c1<=P,g,d),B_T=(tb and f,g,d),B_G=(gb,g),
              C_T=(tc and o not in (L,U),d),C_L=(tc and L<P and o<P and o!=L,d),
              C_H=(tc and P<U and o>P and o!=U,d),C_G=(gc,g),
              A_HG=(ah and H>U,g,d),A_Q=(ga and z>H and V>H,g),
              B_Q=(gb and f and z>P and V>P,g),B_E=(by and c6>P,g,d),
              B_S=(tb and f and o!=P,g,d),C_LG=(tc and L<P and o<P and o!=L,g,d),
              C_HG=(tc and P<U and o>P and o!=U,g,d),C_Q=(gc and c10<=U<min(z,V),g),
              C_J=(q and gc and z>U and V>U and Q("99.5")<=U<Q("100.5"),g,d))
    return dict(A=a,B=b,C=c),rows


def run():
    _,_,text=read()
    masks=[]
    answers=[]
    for row in text.splitlines():
        if not row.startswith("| "):
            continue
        r=[x.strip() for x in row.split("|")[1:-1]]
        if r[0].isdigit():
            assert int(r[0])==len(answers)
            answer=example(int(r[0]),Q(r[1].replace(",",".")))
            assert "".join(str(int(v)) for v in answer[0].values())==r[3]
            answers.append(answer)
        elif r[0][:2] in ("A_","B_","C_"):
            key=r[0]
            yes,no=map(int,r[1:])
            a,b=answers[yes],answers[no]
            assert a[0][key[0]] and not b[0][key[0]]
            assert a[1][key]==b[1][key] and a[1][key][0] and None not in a[1][key]
            masks.append((key,yes,no))
    assert len(answers)==17 and len(masks)==len(set(k for k,_,_ in masks))==20
    # Explicit witnesses after each single-name and single-year omission.
    checks=0
    mins=Counter()
    for years in (4,3):
        for omit in [None,*range(17),*range(17,17+years)]:
            active=[(i,(y,j),(i+j)%17) for i in range(17) for y in range(years) for j in range(34)
                    if omit not in (i,17+y)]
            for _,yes,no in masks:
                sides=[{(i,t) for i,t,k in active if k==v} for v in (yes,no)]
                common=set.intersection(*({i for i,t in cells} for cells in sides))
                coverage=[(len({t for i,t in side if i in common}),len(common)) for side in sides]
                assert all(n>=20 and p>=5 for n,p in coverage)
                mins.update(coverage)
                checks+=1
    print(len(answers),len(masks),checks,min(k[0] for k in mins),min(k[1] for k in mins))


if __name__=="__main__":
    run()
