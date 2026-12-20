"""Common declarations for S6-07. Prices in FIELDS are for reporting only."""
BRANCHES="Q AS AU AL AP A BH BL B CO CH C".split()
NAMES=("REF",*BRANCHES,*("E_"+p for p in BRANCHES))
ARM=("CTRL",*NAMES)
IDS=tuple("S6-07:"+p for p in ARM)
QUOTES="open high low close volume".split()
LEVELS="O C5 C9 C13 O14 C14 W H1 L1 M1 m1 H2 L2 M2 m2".split()
EXTREMA="H1 L1 M1 m1 H2 L2 M2 m2".split()
POSITIONS=[name+"_"+k for name in EXTREMA for k in ("first","last","count")]
LABELS="p1 p2 orient shrink_top shrink_bottom roof floor reach close_break middle extent cell".split()
FLAGS="straddle1 straddle2 narrower alternating mixed run hold opens_above".split()
CONTEXT="ticker den source_id at bar cause gaps zeros flat state".split()
FIELDS=CONTEXT+LEVELS+POSITIONS+LABELS+FLAGS+["trace","signs"]+BRANCHES
PREFIX=["source_id",*(f"slot{i}" for i in range(15))]


def blank():
    return dict({x:False for x in BRANCHES+FLAGS},
                **{x:-1 for x in POSITIONS+LABELS},
                **{x:float("nan") for x in LEVELS},trace="",signs="")
