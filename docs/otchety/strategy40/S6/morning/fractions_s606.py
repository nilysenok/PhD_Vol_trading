"""Independent. Advance a state machine by one observed close, using rational arithmetic."""
from fractions import Fraction


def solve(prior,prices,closing):
    order=sorted(enumerate(prior),key=lambda p:(p[1],p[0]))
    L,U=Fraction(order[1][1]),Fraction(order[4][1])
    bars=[[Fraction(float(v)) for v in row] for row in prices]
    P=Fraction(closing)
    O=bars[0][0]
    F=min(b[2] for b in bars[:3])
    H=max(b[1] for b in bars[:3])
    close=bars[-1][3]
    out={k:float(v) for k,v in zip("L U O P F H C0 C1 C2 C8".split(),
            [L,U,O,P,F,H,bars[0][3],bars[1][3],bars[2][3],close])}
    if not (L<U and H>F):
        return dict(**out,state="FLAT")
    seen={}
    averages=[]
    moved_k=moved_r=False
    gross=mass=Fraction()
    for i,(_,hi,lo,x,w) in enumerate(bars):
        mass+=w
        gross+=(hi+x+lo)*w/3
        avg=gross/mass
        if i<=1 and L<x<U:
            seen.setdefault("accepted",i)
        if i>2:
            if L<x<U:
                seen.setdefault("back",i)
            if x>U:
                seen.setdefault("jumped",i)
            if hi>=H:
                seen.setdefault("touch",i)
            if hi>H:
                seen.setdefault("break_high",i)
            if x>H:
                seen.setdefault("j",i)
        if O<P:
            if hi>=P:
                seen.setdefault("hit",i)
            if x>P:
                seen.setdefault("past",i)
            if x>=P:
                seen.setdefault("g",i)
            if "g" not in seen and x>avg:
                seen.setdefault("first_w",i)
            if "u" in seen and x<P:
                seen.setdefault("under",i)
            if "k" in seen:
                if x>avg and "r" not in seen:
                    seen["r"]=i
                    moved_r=x<=averages[i-1]
            elif "u" in seen:
                if i<8 and x<=avg:
                    seen["k"]=i
                    moved_k=x>averages[i-1]
            elif i<7 and x>=P and x>avg:
                seen["u"]=i
        averages.append(avg)
    if "g" not in seen:
        seen.pop("first_w",None)
    answers={"Q"}
    if "j" in seen:
        answers.add("T")
    if H<close:
        answers.add("RH")
    if L<close<U:
        answers.add("Z")
        if bars[2][3]<L:
            answers.add("AD")
            if "accepted" in seen:
                answers.add("A")
        if "RH" in answers:
            answers.add("BZ")
            if L<bars[seen["j"]][3]<U:
                answers.add("B")
    if close>P and close>averages[-1]:
        answers.add("CP")
        if O<P:
            answers.add("CF")
            if "u" in seen:
                answers.add("CU")
                if "r" in seen:
                    answers.add("C")
    gate=0 if O<L else (4 if O>U else 2)
    return dict(**out,**seen,**{name:True for name in answers},state="READY",
                trace=";".join(f"{w.numerator}/{w.denominator}" for w in averages),
                moved_k=moved_k,moved_r=moved_r,
                below_r="r" in seen and bars[seen["r"]][3]<P,
                same_g="u" in seen and seen["u"]==seen["g"],end_r=seen.get("r")==8,
                A_cell=gate+(1 if close<=(L+U)/2 else 2),
                B_cell=(1 if H<L else 3)+int((close-H)/(H-F)>Fraction(1,2)),
                C_cell=(1 if (P-O)/(U-L)<=Fraction(1,2) else 3)+int((close-P)/(U-L)>Fraction(1,2)))
