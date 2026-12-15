from collections import Counter
import math


def years(day):
    y = int(day[:4])
    return y, y+1


def step(day):
    return 2 if day < '2014-09-01' else 1


def quant(raw, day):
    unit = step(day)
    q = round(raw / unit) * unit
    if abs(q-raw) > unit / 4 or q < 0:
        raise ValueError('grid')
    return q


def circles(paths):
    for p in paths:
        r = p['rect']
        if (p['fill'] and 1 < r.width < 18 and
                0.9 < r.height/r.width < 1.1 and
                sum(a[0]=='c' for a in p['items']) >= 4):
            yield (r.x0+r.x1)/2, (r.y0+r.y1)/2, r.width


def count(day, centres, gap, marks, to8):
    freq = Counter()
    residual = 0.
    for x,y,w in marks:
        for a,k in zip(centres, years(day)):
            if abs(x-a) < gap/2:
                raw = to8(y)
                q = quant(raw, day)
                residual = max(residual, abs(q-raw))
                freq[k,q] += 1
    if set(k for k,q in freq) != set(years(day)):
        raise ValueError('columns')
    return freq, residual
