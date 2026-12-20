"""A later protected order competes against a similarly protected immediate order."""
from .orders import source,install,parts as detail,coverage,PAIRS,GROUPS,FILES,VARIABLE


def calendar(h):
    return dict(A=h+6,B=46,C=51,D=h,T=h)


def rules(p):
    src,h=source(p)
    return install(p,src,calendar(h))


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'DT') and min(t['shifted'])>=20


def checks(k,s):
    return dict(price=min(s['base']['extra'][k]['quote'])>0)
