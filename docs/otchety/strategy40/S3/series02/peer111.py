"""Reconstruct the last closed trade from the independent execution tape."""
import numpy as np
import peer70


def accept(g,key,t,j,entry_order,first,trigger,last):
    if g['month'][last]!=g['month'][t]:
        return True
    if key=='A':
        return not g['c'][t,j]<g['c'][trigger,j]
    if key=='B':
        if g['c'][trigger,j]>=g['c'][entry_order,j]:
            return True
        border = [g['h'][s,j] for s in range(trigger,t) if not g['k'][s,j] and np.isfinite(g['o'][s,j])]
        return bool(border) and all(v<g['c'][t,j] for v in border)
    if key=='C':
        if sum(np.isfinite(g['o'][p,j]) for p in range(first,last))>45:
            return True
        support = []
        for end in range((t+1)//9*9,0,-9):
            if np.isfinite(g['o'][end-9:end,j]).sum()==9:
                support.append(min(g['l'][end-9:end,j]))
                if len(support)==2:
                    return support[0]>support[1]
    return False


def queue(g,key):
    class Replay(peer70.PositionQueue):
        def observe_close(self,time,overnight):
            super().observe_close(time,overnight)
            end = time+1 if overnight else time+2
            for j in np.where(self.orders[time]>0)[0]:
                sold = np.where(self.fills[:end,j]<0)[0]
                if not len(sold) or not self.right[sold[-1],j]:
                    continue
                last = sold[-1]
                first = np.flatnonzero(self.fills[:last,j]>0)[-1]
                entry_order = np.flatnonzero(self.orders[:first,j]>0)[-1]
                trigger = np.flatnonzero(self.orders[first-1:last,j]<0)
                if len(trigger) and not accept(g,key,time,j,entry_order,first,first-1+trigger[0],last):
                    self.buy_at[j] = -1
                    self.orders[time,j] = 0
    return Replay


def model(g,key):
    path = np.zeros_like(g['k'])
    for j in range(path.shape[1]):
        prior = None
        ix = np.flatnonzero(np.isfinite(g['o'][:,j]) | ~g['right'][:,j])
        live = g['k'][ix,j] & g['right'][ix,j]
        changes = np.diff(np.r_[0,live,0])
        for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            if a and not g['right'][ix[a-1],j]:
                prior = None
            for t in ix[a:b]:
                if prior is None or accept(g,key,t,j,*prior):
                    stop = ix[b] if b<len(ix) else len(path)
                    path[t:stop,j] = True
                    prior = (t,t,stop,stop) if stop<len(path) and g['right'][stop,j] else None
                    break
            if b<len(ix) and not g['right'][ix[b],j]:
                prior = None
    return path
