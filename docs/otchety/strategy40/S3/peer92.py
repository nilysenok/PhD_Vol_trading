import numpy as np


def signals(g):
    result = {k:np.zeros_like(g['k']) for k in ('ok','A','B','C')}
    result['peak'] = np.zeros_like(g['c'])
    for j in range(17):
        prices,lows,highs = [],[],[]
        for i in np.where(np.isfinite(g['c'][:,j]))[0]:
            prices.append(g['c'][i,j])
            lows.append(g['l'][i,j])
            highs.append(g['h'][i,j])
            if not (i%9==8 and g['k'][i,j] and len(prices)>=47 and
                    np.isfinite(g['c'][i-8:i+1,j]).all()):
                continue
            result['ok'][i,j] = True
            last,prev,old = [min(lows[k-9:k] if k else lows[-9:]) for k in (0,-9,-18)]
            high = max(highs[-9:])
            result['peak'][i,j] = high
            result['A'][i,j] = last<prev and high-last>max(highs[-18:-9])-prev
            result['B'][i,j] = sum(int(a>b) for a,b in zip(prices[-9:],prices[-10:-1]))>=5
            changes = np.log(np.array(prices[-46:-1])/np.array(prices[-47:-2]))
            scale = np.sqrt(np.sum(changes[changes<0]**2)/45)
            result['C'][i,j] = prev>old and prices[-1]<prev*np.exp(-scale)
    return result


def resize(g,events,key,held,delays):
    w = np.zeros_like(held,float)
    reduced,finished = np.zeros((2,17),bool)
    line = np.zeros(17)
    pending = np.full(17,-1)
    for t,live in enumerate(held):
        pending[~live] = -1
        finished[~live] = False
        reduced[~live] = False
        if t%9==8:
            ok = events['ok'][t]&live&~finished
            cut = ok&~reduced&events['C' if key=='C' else 'A'][t]
            pending[cut] = t+(delays[1] if delays else 0)
            line[cut] = events['peak'][t,cut]
            if key=='B':
                add = ok&reduced&events['B'][t]&(g['c'][t]>line)
                pending[add] = t+(delays[0] if delays else 0)
        due = (pending==t)&np.isfinite(g['o'][t])
        finished[due] = reduced[due]
        reduced[due] = ~reduced[due]
        w[t] = live*(1.-.5*reduced)
    return w
