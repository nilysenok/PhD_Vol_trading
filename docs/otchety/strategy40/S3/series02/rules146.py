import numpy as np
from unittest.mock import patch
import author70


def features(g):
    arr = g['c']
    low,high,local,daily = (np.zeros_like(arr,bool) for _ in range(4))
    for j in range(arr.shape[1]):
        t = np.flatnonzero(np.isfinite(arr[:,j]))
        if len(t)>=10:
            w = np.lib.stride_tricks.sliding_window_view(arr[t,j],10)
            low[t[9:],j] = w[:,-1]<w[:,:9].min(1)
            high[t[9:],j] = w[:,-1]>w[:,:9].max(1)
        ix = np.arange(1,len(arr)+1)
        def last(mask):
            return np.maximum.accumulate(np.where(mask,ix,0))
        local[:,j] = last(low[:,j])>last(high[:,j])
        days = g['l'][:,j].reshape(-1,9)
        good = np.flatnonzero(np.isfinite(days).all(1))
        event = np.zeros(len(ix),int)
        close = 9*good[1:]+8
        event[close] = np.where(arr[close,j]<days[good[:-1]].min(1),1,-1)
        daily[:,j] = last(event>0)>last(event<0)
    return dict(low=low,high=high,local=local,daily=daily)


def plan(g):
    return dict.fromkeys('ABCHPGQJR',g['k']&g['right'])


def execute(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    saved = np.zeros_like(target)
    cost = np.zeros(m)
    partial = np.zeros_like(target)
    class Rule(author70._Queue):
        old = new = due = -1
        def change_right(self,t,old,new,last,new_month,entry,exit_,k0):
            end = self.held&~old
            self.old = self.new = self.due = -1
            keep = np.zeros(m,bool)
            gone = np.flatnonzero(self.held&old&~new&g['k'][t-1]&(self.sell_at<0))
            added = np.flatnonzero(~old&new&g['k'][t-1]&~self.held)
            rank = int(key in 'CJR')
            if key in 'BGQCJR' and len(gone)>rank and len(added):
                self.old,self.new = gone[rank],added[0]
                keep[self.old] = key!='Q'
                events[t,0,self.old] = True
                if rank:
                    self.due = t+exit_-1
            super().change_right(t,old|end,(new|keep)&~end,last,new_month,entry,exit_,k0)

        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            saved[t] = self.held
            cost[fills>0] = p[fills>0]
            if t:
                partial[t] = partial[t-1]&self.held
            j = self.old
            if j>=0 and 0<=self.due<=t and np.isfinite(p[j]):
                partial[t,j] = self.held[j]
                self.due = -1

        def close(self,i,valid,state,right,entry,exit_,orders):
            st = state.copy()
            allow = right.copy()
            if key in 'AH':
                st &= self.held|~g['local'][i]
            if key in 'AP':
                st &= ~g['daily'][i]
            j,p = self.old,self.new
            if j>=0:
                if key in 'BGQ':
                    release = not self.held[j] and not saved[i,j]
                    if not (release and (key=='G' or g['high'][i,p])):
                        st[p] = False
                if self.held[j] and key!='Q':
                    allow[j] = True
                    st[j] = g['k'][i,j]
                    if key in 'CJR' and valid[j] and self.sell_at[j]<0 and st[j]:
                        damage = (self.held[p] and saved[i,p] and g['k'][i,p]
                                  and g['c'][i,p]<cost[p])
                        if (damage or key=='J') and (g['low'][i,j] or key=='R'):
                            events[i,2,j] = True
                            st[j] = False
            super().close(i,valid,st,allow,entry,exit_,orders)
            if p>=0 and orders[p]>0:
                events[i,1,p] = True
                if key in 'BGQ':
                    self.old = self.new = -1
    with patch.object(author70,'_Queue',Rule):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held']-partial*.5
