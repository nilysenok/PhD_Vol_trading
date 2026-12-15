"""Exactly the registered1728 cells; keys exist only after global prepare-PASS."""
from timeline import blocks
from composition import NAMES

PAIRS=('J/R','J/E','J/L','E/R','L/R','E/L')
MODELS=('R','J','E','L')

def keys(admitted=True):
    if not admitted:return []
    out=[]
    for b,y in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(y):
            def add(kind,rule,ticker='ALL',estimate='none'):
                out.append((b,block,22,kind,rule,ticker,estimate))
            for menu in ('S','C'):
                for m in MODELS:add('loss',menu+'_'+m)
                for p in PAIRS:
                    add('contrast',menu+':'+p)
                    if block==str(y):
                        add('stability',menu+':'+p)
                        for n in NAMES:add('name',menu+':'+p,n)
                for pair in PAIRS[:3]:
                    for m in MODELS:add('price_diag',menu+':'+pair,estimate=m)
            for r in ('B','XP','T'):add('source_reference',r)
            for m in MODELS:add('mean_diag','mu_'+m)
            for p in PAIRS[:3]:add('action_interaction',p)
            add('feature_diag','z_hat/z_bar')
            for n in NAMES:add('fit','JOINT',n)
    if len(out)!=1728 or len(set(out))!=1728:raise AssertionError('registered keys')
    return out

def attempt(key):return int(key[3]=='loss')
def repeat(key):return int(key[3]=='loss'and key[4]in ('S_R','C_R'))
