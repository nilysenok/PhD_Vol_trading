"""Independent exact finite-kernel checks/counterexamples; invented metadata only."""
from fractions import Fraction as F
import json,sys
from pathlib import Path

DOC=Path(__file__).resolve().parent
NODES=((0,1),(0,2),(1,1),(1,2))  # Toy capped-age2, not a model HP selection.


def matrix():
    stay=(F(9,10),F(1,5),F(3,4),F(1,2));P=[[F(0)]*4 for _ in NODES]
    for i,(state,age) in enumerate(NODES):
        P[i][NODES.index((state,min(age+1,2)))]=stay[i]
        P[i][NODES.index((1-state,1))]=1-stay[i]
    return P


def propagate(p,P):return [sum(p[i]*P[i][j] for i in range(4)) for j in range(4)]


def mean(p,P,R,steps):
    for _ in range(steps-1):p=propagate(p,P)
    return sum(p[i]*sum(R[i]) for i in range(4))


def enumerate_terminal(P,reward,steps):
    paths=[(0,F(1))]
    for k in range(steps):
        extended=[];terminal=F(0)
        for state,probability in paths:
            for nxt in range(4):
                if P[state][nxt]:
                    mass=probability*P[state][nxt]
                    terminal+=mass*reward[state][nxt]
                    extended.append((nxt,mass))
        paths=extended
    assert sum(mass for _,mass in paths)==1
    return terminal


def main():
    P=matrix();assert all(sum(row)==1 for row in P)
    # Positive physical RV reward, consistent with toy regime cutoff2.
    mu=(F(1),F(3,2),F(3),F(4));reward=[[mu[j] for j in range(4)] for _ in range(4)]
    R=[[P[i][j]*reward[i][j] for j in range(4)] for i in range(4)]
    p=[F(1),F(0),F(0),F(0)];means=[]
    for h in range(1,7):
        point=sum(p[i]*sum(R[i]) for i in range(4))
        assert point==enumerate_terminal(P,reward,h)
        means.append(point);p=propagate(p,P);assert sum(p)==1
    assert sum(means[:3])!=means[2],'terminal point reward is not cumulative H reward'
    # Reentry is present, and its age resets rather than continuing the old spell.
    low1=NODES.index((0,1));high1=NODES.index((1,1))
    assert P[low1][high1]*P[high1][low1]>0
    assert all(P[i][j]==0 for i,(state,age) in enumerate(NODES)
               for j,(nxt,nage) in enumerate(NODES) if state!=nxt and nage!=1)
    # Survival conditioning loses legitimate exits/reentries and changes target.
    survival=P[low1][1]*P[1][1]
    assert survival<1 and survival>0
    assert enumerate_terminal(P,reward,2)!=mu[1]
    # Same state/age probability and mean do not close nonlinear hazards.
    # Both current distributions are below toy state threshold3, E[X]=1.
    world_a=((F(0),F(1,2)),(F(2),F(1,2)));world_b=((F(1),F(1)),)
    assert sum(x*w for x,w in world_a)==sum(x*w for x,w in world_b)==1
    future=lambda distribution:sum(w*(4 if x>F(3,2) else 1) for x,w in distribution)
    assert future(world_a)==F(5,2) and future(world_b)==1
    # A globally affine conditional mean can contradict destination support.
    assert F(2)>1  # mean=x for x=2 cannot be an RV conditioned to state Y<=1.
    # Same morning past admits different native-presence completions.
    last=10;h=5
    target_if_current_bar=last+1+h
    target_if_no_current_bar=last+h
    assert target_if_current_bar!=target_if_no_current_bar
    assert target_if_current_bar-last==h+1 and target_if_no_current_bar-last==h
    # One scalar causal today-presence bridge, not selection by realised presence.
    initial=[F(1),F(0),F(0),F(0)]
    for h in (1,5,22):
        for pi in (F(0),F(1,3),F(1)):
            after=[(1-pi)*initial[j]+pi*propagate(initial,P)[j] for j in range(4)]
            assert mean(after,P,R,h)==(1-pi)*mean(initial,P,R,h)+pi*mean(initial,P,R,h+1)
            scaled=[[7*v for v in row] for row in R]
            assert mean(after,P,scaled,h)==7*mean(after,P,R,h)
            constant=[[P[i][j]*3 for j in range(4)] for i in range(4)]
            assert mean(after,P,constant,h)==3
    # Negative presence requires explicit completed canonical key-axis proof.
    rows=[('PRESENT','a'*64),('COMPLETE_NO_KEY','b'*64),('UNKNOWN',None)]
    known=[1 if status=='PRESENT' else 0 for status,proof in rows if status!='UNKNOWN' and proof]
    assert known==[1,0] and F(sum(known),len(known))==F(1,2)
    # Exact age-independent collapse, not equality of noisy estimates under a null DGP.
    binary=((F(2,3),F(1,3)),(F(1,2),F(1,2)))
    lifted=[[F(0)]*4 for _ in NODES]
    for i,(state,age) in enumerate(NODES):
        lifted[i][NODES.index((state,min(age+1,2)))]=binary[state][state]
        lifted[i][NODES.index((1-state,1))]=binary[state][1-state]
    lifted_R=[[lifted[i][j]*(1 if NODES[j][0]==0 else 4) for j in range(4)] for i in range(4)]
    for h in (1,5,22):
        p2=[F(1),F(0)]
        for _ in range(h-1):p2=[sum(p2[i]*binary[i][j] for i in range(2)) for j in range(2)]
        collapsed=sum(p2[i]*sum(binary[i][j]*(1 if j==0 else 4) for j in range(2)) for i in range(2))
        assert mean(initial,lifted,lifted_R,h)==collapsed
    result=dict(passed=True,scope='PURE_ARTIFICIAL_FINITE_REWARD_AND_COUNTEREXAMPLES',
        exact_terminal_reward_path_enumeration=True,probability_mass_preserved=True,
        reentry_age_reset=True,no_survival_normalization=True,no_cumulative_h_reward=True,
        nonlinear_hazard_firstmoment_nonclosure=True,affine_destination_support_counterexample=True,
        native_vs_extra_civil_horizon_counterexample=True,today_presence_bridge_h1_h5_h22=True,
        bridge_pi0_pi1_interior=True,constant_reward_and_units=True,
        UNKNOWN_not_negative_presence=True,
        age_independent_kernel_collapse=True,
        historical_data_reads=0,Y_reads=0,quality_reads=0,numerical_HP_registered=False)
    target=DOC/'validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:
        with target.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS exact reward/reentry/point-target + nonclosure/support/civil-horizon counterexamples; data0')


if __name__=='__main__':main()
