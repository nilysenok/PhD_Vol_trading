"""Names shared by the two morning implementations. Indices always refer to M10 slots."""
BRANCHES="Q T RH Z AD A BZ B CP CF CU C".split()
NAMES=("REF",*BRANCHES,*("E_"+p for p in BRANCHES))
ARM=("CTRL",*NAMES)
IDS=tuple("S6-06:"+p for p in ARM)
QUOTES="open high low close volume".split()
LEVELS="L U P O F H C0 C1 C2 C8 old pre".split()
EVENTS_AT="accepted back jumped touch break_high j hit g past first_w u k r under".split()
FLAGS="moved_k moved_r below_r same_g end_r".split()
CONTEXT="ticker den source_id at bar prior own last prebar previous_count previous_slots cause gaps zeros state".split()
FIELDS=(CONTEXT+LEVELS+EVENTS_AT+[k+"_minute" for k in EVENTS_AT]+FLAGS+
        ["A_cell","B_cell","C_cell","trace"]+BRANCHES)
PREFIX=["source_id",*(f"prev{i}" for i in range(41,47)),*(f"slot{i}" for i in range(9))]


def blank():
    return dict({x:False for x in BRANCHES+FLAGS},
                **{x:-1 for x in EVENTS_AT+["A_cell","B_cell","C_cell"]},
                **{x:float("nan") for x in LEVELS},trace="")
