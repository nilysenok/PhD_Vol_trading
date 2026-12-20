"""Campaign by campaign suppression of sales and fractional repurchase."""
from unittest.mock import patch
import numpy as np
import s3hold as hold
import author70


def plan(g):
    k = g['k']
    data = {x:np.zeros_like(k) for x in 'ACH'}
    data['B'] = np.zeros_like(g['o'],float)
    for j in range(k.shape[1]):
        prev = False
        last = None
        slow = False
        active = False
        floor = None
        protect = False
        bought = 0.
        trigger = None
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        for pos,i in enumerate(t):
            c = g['c'][i,j]
            if pos>=90:
                w = t[pos-90:pos]
                if c>max(g['h'][w,j]):
                    slow = True
                elif c<min(g['l'][w,j]):
                    slow = False
            if k[i,j] and not prev:
                floor = min(last[1],g['l'][i,j]) if last and c>last[0] else None
                last = c,g['l'][i,j]
                active = False
            prev = k[i,j]
            if not g['right'][i,j] or (pos and not g['right'][t[pos-1]:i,j].all()):
                active = protect = False
                bought = 0.
                trigger = None
            if not g['right'][i,j]:
                continue
            data['H'][i,j] = slow
            if prev:
                if not active:
                    protect = slow
                    active = True
                if not bought and (trigger is None or np.log(c/trigger)>.001):
                    bought = 1. if trigger is None else .5
            else:
                if bought:
                    trigger = c
                    bought = 0.
                if floor is None or c<floor:
                    floor = None
            protect &= slow
            if not prev and (pos==0 or not data['A'][t[pos-1],j] or
                             not g['right'][t[pos-1]:i,j].all()):
                floor = None
            data['A'][i,j] = prev or floor is not None
            data['C'][i,j] = prev or protect
            data['B'][i,j] = bought
    data['D'] = data['B']>0
    return data


def execute(g,key,delays,target):
    amounts = np.ones_like(g['o'])
    if key in 'BD':
        class Repurchase(author70._Queue):
            def __init__(self,count):
                super().__init__(count)
                self.ref = np.zeros(count)

            def opening(self,idx,price,right,fills):
                super().opening(idx,price,right,fills)
                self.ref[fills<0] = price[fills<0]
                self.ref[~right] = 0
                if key=='B':
                    amounts[idx,(fills>0)&(self.ref>0)] = .5

            def close(self,idx,valid,state,right,entry,exit_,orders):
                super().close(idx,valid,state,right,entry,exit_,orders)
                for j in np.flatnonzero((orders>0)&(self.ref>0)):
                    if np.log(g['c'][idx,j]/self.ref[j])<=.001:
                        orders[j] = 0
                        self.buy_at[j] = -1
        ctx = patch.object(author70,'_Queue',Repurchase)
        live = g['k']
    else:
        ctx = hold.queues(g)[0] if key in 'AC' else patch.object(author70,'_Queue',author70._Queue)
        live = target.copy()
        live[~np.isfinite(g['o'])] = False
        for i,j in zip(*np.where(~np.isfinite(g['o']))):
            if i:
                live[i,j] = live[i-1,j]
    with ctx:
        x = author70.execute(g['o'],live,g['right'],g['month'],*delays)
    from money import model
    return x,model(x['held'],amounts)
