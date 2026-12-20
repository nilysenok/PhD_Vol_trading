"""Public aggregate identities. The caller supplies data frames, never a market reader."""
from cash503 import Check, verify_cash, flags, masks, reconcile
from support503 import read_strata
from paths503 import first, partition, graph, stages


def audit(t,attempts):
    near=Check()
    cash,omitted=verify_cash(t,near)
    scores,front=flags(t,near)
    pairs,changed=reconcile(t,cash,near)
    support=read_strata(t,omitted,near)
    signs=masks(t,attempts,near)
    windows=first(t)
    orders=partition(t,windows,near)
    amounts=stages(t,pairs,scores,support,near)
    different=graph(t["dominance"],scores)
    return dict(front=front, coordinate_sign_differences=different, activity=changed,
                windows=windows, orders=orders, support=support, money=amounts, masks=signs,
                numeric=near.count, peak=near.peak)
