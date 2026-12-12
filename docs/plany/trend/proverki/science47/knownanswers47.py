"""Tiny stdlib scientific examples and byte bindings, not a financial model."""
import argparse,hashlib
from fractions import Fraction as F
from pathlib import Path
HERE=Path(__file__).resolve().parent
def check():
    assert hashlib.sha256((HERE/'SCIENCE47_BODY.md').read_bytes()).hexdigest()=='239d6678a8f4b6dc0b587de113c1f33c761d6b9b9e71455e136b4ea5c055f6d2'
    assert hashlib.sha256((HERE/'SCIENCE_PEER.json').read_bytes()).hexdigest()=='d8a15409547ee2b545072fb67f46c2e9c6378120594bb837f55d327c8e8422ac'
    # A/C convex capital and net-one-fee, no averaging rounded book P&L.
    a=[F(1,3)]*3+[F(0)]*3;b=[F(0)]*3+[F(1,3)]*3
    u=[(x+y)/2 for x,y in zip(a,b)]
    assert sum(u)==1 and max(u)==F(1,6) and [17*x for x in u]==[F(17,6)]*6
    assert F(17,3)!=F(17,6)  # fixed nominal scale distinct from actual union weights
    old1,old2,new1,new2=F(1,2),F(0),F(0),F(1,2)
    assert abs((new1+new2-old1-old2)/2)==0 and (abs(new1-old1)+abs(new2-old2))/2==F(1,2)
    # B finite examples of entry quorum and hold-to-zero.
    for q,want in [(2,[0,1,1,0]),(3,[0,0,0,0])]:
        on=False;got=[]
        for n in [0,2,1,0]:on=(n>0) if on else n>=q;got.append(int(on))
        assert got==want
    on=False;got=[]
    for n in [0,3,1,0]:on=(n>0) if on else n>=3;got.append(int(on))
    assert got==[0,1,1,0]
    known_long,unknown=1,1
    assert known_long<2<=known_long+unknown  # flat entry UNKNOWN -> no entry
    assert not (known_long==0)  # held OR can be proved by one known long
    known_long,unknown=0,1
    assert known_long==0 and unknown>0  # held exit cannot be known -> STOP, not0
    previous=None;inside=None;upper_break=True;lower_break=False
    assert inside is previous and upper_break is True and lower_break is False
    # C N+2 strictly signed pattern and target-clock timer, no full backtest.
    def setup(c,n):return len(c)==n+2 and all(c[i]>c[i+1] for i in range(n)) and c[-1]>c[-2]
    assert setup([4,3,2,3],2) and not setup([4,3,3,4],2) and setup([5,4,3,2,3],3)
    entry_session=7;assert not (7-entry_session>=1) and 8-entry_session>=1
    last_exit_key=100;assert not 100>last_exit_key and 101>last_exit_key
    # A clock: calendar ordinal phase and observed K, no future month length.
    assert (2015-1970)*12%2==0 and ((2015-1970)*12+1)%2==1
    observed=5;assert observed<6 and observed<11
    print('PASS body239d/peerd8a bindings and pure scalar known answers; no data/model/ROOT writes')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');a=ap.parse_args()
    if a.check:check()
    else:print('CONDITIONAL SCIENCE EXAMPLES ONLY; no publication/code/count authorization')
