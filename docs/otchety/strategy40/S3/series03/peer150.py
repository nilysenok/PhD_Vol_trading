from daily3 import view,pick,empty,assign
import numpy as np


def schedule(d):
    rights,moves = empty(d,'ABCDEFH')
    last = {}
    gap = -1
    meet = -1
    queued = {}
    for i in np.where(d['row'])[0]:
        info = view(d,i)
        act = set('ABCDEFH') if not d['row'][i-1] else set()
        if info.price:
            names = {'A':info.price[0],'H':info.lead,
                     'B':next((j for j in info.pace if j in info.passed),None)}
            if info.lead is None:
                gap = i
            else:
                if meet>=0 and gap>meet and last['H']!=info.lead:
                    act.add('C')
                meet = i
            for key,leader in names.items():
                if leader is not None and last.get(key)!=leader:
                    act.add(key)
                    last[key] = leader
        fresh = pick(info)
        for key in rights:
            assign(i,rights,moves,key,queued.get(key,fresh),key in act or key in queued)
        queued = {y:fresh for x,y in zip('ABC','DEF') if x in act and d['row'][i-1]}
    return rights,moves
