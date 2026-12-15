"""Registered ledger keys; no experimental values or dynamic extra cuts."""
from timeline import blocks,NAMES
from account_r17 import RULES,PAIRS

def keys():
    out=[]
    for branch,year in (('E2016',2016),('E2018',2018)):
        for block,_,_ in blocks(year):
            add=lambda kind,rule,ticker='ALL':out.append((branch,block,'22',kind,rule,ticker))
            for rule in RULES:add('loss',rule)
            for rule in ('B','XP','T'):add('source_reference',rule)
            for new,base in PAIRS:add('contrast',new+'/'+base)
            for rule in ('mu0','mu1','muE'):add('mean_diag',rule)
            add('feature_diag','b')
            for rule in ('S1/S0-C1/C0','S1/SE-C1/CE'):add('action_interaction',rule)
            for name in NAMES:add('fit','joint',name)
            if block==str(year):
                for new,base in PAIRS:
                    add('stability',new+'/'+base)
                    for name in NAMES:add('name',new+'/'+base,name)
    if len(out)!=900 or len(set(out))!=900:raise AssertionError('registered key count')
    return out

def attempts(key):return int(key[3]=='loss')
