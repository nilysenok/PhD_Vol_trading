import numpy as np
from roles3 import check,pick
from night3 import walk,order


def collect(d):
    counts = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','missing','release')}
    def choose(p,held,s,initial,now):
        rank = order(p,d)
        names = pick(p)
        if initial:
            s.update(last=p.day,prior=rank,delay={'C':{},'F':{}})
            return dict.fromkeys('ABCDEF',names)
        out = {}
        if s['prior'][2] is not None and rank[2]!=s['prior'][2]:
            for i,k in enumerate('BE'):
                if rank[i]!=s['prior'][i] and rank[i]==s['prior'][2]:
                    out[k] = names
                    if k=='B':
                        counts[k][p.day,rank[i]] += 1
        s['prior'] = rank
        if now:
            out.update({k:names.copy() for k in 'ADCF'})
            s['delay'] = {'C':{},'F':{}}
            for j in names-held['H']:
                path = walk(d,p.day,s['last'],j)
                if path is None:
                    counts['missing'][p.day,j] = 1
                    for k in 'ADCF':
                        out[k].discard(j)
                    continue
                total = sum(path[0])+sum(path[1])
                for i,k in enumerate('AD'):
                    if round(total-max([0]+path[i]),12)<=0:
                        out[k].remove(j)
                        if k=='A':
                            counts[k][p.day,j] = 1
                for i,k in enumerate('FC'):
                    if round(sum(path[i]),12)<0:
                        s['delay'][k][j] = s['last']
                        out[k].remove(j)
                        if k=='C':
                            counts[k][p.day,j] = 1
            s['last'] = p.day
        else:
            for i,k in enumerate('FC'):
                for j,begin in list(s['delay'][k].items()):
                    path = walk(d,p.day,begin,j)
                    if path and round(sum(path[i]),12)>=0:
                        out.setdefault(k,held[k].copy()).add(j)
                        del s['delay'][k][j]
                        if k=='C':
                            counts['release'][p.day,j] = 1
        return out
    r,m = check(d,'ABCDEF',choose)
    return r,m,counts


def schedule(d):
    return collect(d)[:2]
