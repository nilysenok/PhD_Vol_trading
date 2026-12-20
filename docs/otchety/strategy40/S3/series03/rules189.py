import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEFGIJ'}
    def action(p,s):
        i = p.day
        out = {}
        if p.init:
            return dict.fromkeys(stats,p.target)
        k = d['hour_k'][i-1]
        off = (~k).any(0)
        rise = (k&~np.vstack([d['hour_k'][i-2,-1],k[:-1]])&np.isfinite(d['hour_c'][i-1])).any(0)&k[-1]
        op = d['hour_o'][i-5:i,0]
        cl = d['c'][i-6:i]
        valid = np.isfinite(op).all(0)&d['fresh'][i-6:i].all(0)
        gap = valid&(np.log(op/cl[:-1]).sum(0).round(12)>0)
        room = valid&(np.log(cl[1:]/op).sum(0).round(12)>0)
        pool = p.target if p.meeting else p.previous['H']
        for tag,tests in [('E',gap),('I',room),('B',(gap&room)|(p.previous['B']&(gap|room)))]:
            result = pool&tests
            if not np.array_equal(result,p.previous[tag]) or p.meeting:
                out[tag] = result
            stats[tag][i,result] = 1
        stats['B'][i,pool&p.previous['B']&(gap^room)] = 2
        org = p.price[0] if len(p.price) and p.price[0]!=p.pace[0] and p.active[p.price[0]] else None
        special = org is not None and org!=s.get('leader')
        s['leader'] = org
        if special:
            out['D'] = p.target&p.active
        for tag in 'AG':
            old = p.previous[tag]
            if not old.any():
                good = rise&d['fresh'][i-2:i].all(0)&np.isfinite(op[-1])
                a = good&(op[-1].round(12)>cl[-2].round(12))
                b = good&(cl[-1].round(12)>op[-1].round(12))
                if a.any() and b.any() and (a|b).sum()>1:
                    winners = p.first[(rise&p.passed)[p.first]][:3]
                    if len(winners):
                        out[tag] = np.isin(np.arange(17),winners)
                        stats[tag][i,winners] = 3
                continue
            remain = old&~off
            if remain.any() and (special if tag=='A' else p.meeting):
                remain = p.target&p.active
            if not np.array_equal(old,remain):
                out[tag] = remain
                stats[tag][i,old&~remain] = 4
        for tag in 'CFJ':
            stock = s.setdefault(tag,dict(dates=np.zeros(17,int),budget=3,org=None))
            j = stock['org']
            if j is not None and (off[j] or not d['hour_k'][i-2,-1,j]):
                stock.update(budget=3,org=None)
            dates = stock['dates']
            dates[off] = 0
            dates[rise] = i
            if not p.meeting:
                continue
            prior = p.previous[tag]
            result = prior&p.target
            ready = p.active if tag=='F' else dates>0
            new = np.flatnonzero(p.target&~prior&ready)
            if len(new):
                y = new[0] if tag=='F' else new[np.argmin(dates[new])]
                if stock['budget']:
                    result[y] = True
                    stats[tag][i,y] = 5
                    if tag!='J':
                        if stock['budget']==3:
                            stock['org'] = p.lead
                        stock['budget'] -= 1
                else:
                    stats[tag][i,y] = 6
            dates[result] = 0
            out[tag] = result
        return out
    r,m = drive(d,'ABCDEFGIJ',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
