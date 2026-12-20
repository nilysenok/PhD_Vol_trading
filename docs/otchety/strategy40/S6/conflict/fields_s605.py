"""Shared output contract, without a trading predicate."""
BRANCHES="ALL AU AD AJ AF A BU BJ BF B CM CX CY CF CG CS C".split()
SINGLES="AU AD BU BJ CM CX CY".split()
FLAGS="a b c s fall out_only no23_c no23_s".split()
ORIENTATION="side_A side_B side_C zones".split()
RATIOS=("W34 W45 W46 X34 Y34 X46 Y46 old new drop enter delta_X delta_Y "
        "h_A h_B h_C omit23").split()
STEPS=[f"{t}_{k}" for k in "ABC" for t in ("first","last")]
COUNTS=[f"{t}_{k}" for k in "ABC" for t in ("up","back","band")]
WINDOWS={"morning":(0,11),"short":(24,29),"initial":(0,34),
         "confirm":(45,46),"day":(0,46)}
for j in range(34,47):
    WINDOWS["X"+str(j)]=(j-11,j-6)
    WINDOWS["Y"+str(j)]=(j-5,j)
SLOTS={"AU":(*range(12),45,46),"AD":tuple(range(47)),"BU":(*range(12),46),
       "BJ":(*range(24,30),46),"CM":(*range(12),46),"CX":(*range(12),*range(35,41)),
       "CY":(*range(12),*range(41,47))}


def blank():
    r=dict.fromkeys(FLAGS+BRANCHES+["local_"+p for p in SINGLES],False)
    r.update(dict.fromkeys(STEPS+COUNTS+ORIENTATION+["move"],-9))
    r.update(dict.fromkeys(RATIOS,""))
    return dict(**r,state="NOT_READY",F=None,U=None,J=None,LJ=None)
