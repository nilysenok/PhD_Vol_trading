"""QLIKE, date decomposition, covariance and support on sealed labels."""
from collections import defaultdict
from fractions import Fraction
from decimal import localcontext
import numeric as nu
from numeric import I, fraction as Q, loss, gain, total, log_ratio
from expression import evaluate, gains as certified_gains


def weights(rows):
    good = [r for r in rows if r['status'] == 'ok']
    names = {r['ticker'] for r in rows}
    counts = {name: sum(r['ticker'] == name for r in good) for name in names}
    for r in good:
        w = Fraction(int(r['num']), int(r['den']))
        if w != Fraction(1, 17 * counts[r['ticker']]):
            raise ValueError('weight differs from exact M17')
        if Q(r['y']) <= 0 or r['tp'] <= r['date']:
            raise ValueError('invalid positive label or target order')
    if len(names) != 17 or any(n == 0 for n in counts.values()):
        return None
    return good


def score(rows, field, method):
    if not rows:
        return None
    bydate = defaultdict(list)
    terms, mse, mae, muerr = [], [], [], []
    for r in rows:
        w, y, f = Q(r['num']) / Q(r['den']), Q(r['y']), Q(r[field])
        terms.append(w * loss(y, f))
        mse.append(w * (y - f) ** 2)
        mae.append(w * abs(y - f))
        muerr.append(w * (y - Q(r['mu_' + method])) ** 2)
        bydate[r['tp']].append((w, y / f))
    day = []
    for values in bydate.values():
        mass = sum(w for w, z in values)
        avg = sum(w * z for w, z in values) / mass
        day.append(mass * loss(avg, 1))
    qlike, daily = total(terms), total(day)
    within = qlike - daily
    if all(len({z for w, z in v}) == 1 for v in bydate.values()):
        within = I.of(0)
    return {'qlike': qlike, 'day': daily, 'within': within,
            'mse': total(map(I.of, mse)), 'mae': total(map(I.of, mae)),
            'mse_mu': total(map(I.of, muerr)), 'n': len(rows)}


def contrast(rows, field, base, method, name_details=True, date_sums=None):
    if not rows:
        return None
    values, elig, changed, mu_gain = [], [], [], []
    gain_inputs, eligible_inputs = [], []
    byname_inputs, bydate_inputs = defaultdict(list), defaultdict(list)
    groups, dates, names = defaultdict(list), defaultdict(list), defaultdict(list)
    raw_dates = defaultdict(list)
    up, down, good_up, bad_up, good_down, bad_down = [], [], [], [], [], []
    counts = {'up': 0, 'down': 0, 'changed_rows': 0, 'eligible_rows': 0}
    eligible_names = set()
    for r in rows:
        w = Fraction(int(r['num']), int(r['den']))
        y, f, b = map(Q, (r['y'], r[field], r[base]))
        d = 1 / b - 1 / f
        l = log_ratio(b, f, nu.PREC)
        g = gain(y, b, f)
        values.append(w * g)
        item=(w,y,b,f)
        gain_inputs.append(item)
        byname_inputs[r['ticker']].append(item)
        bydate_inputs[r['tp']].append(item)
        mw, mr = Q(r['mu_W']), Q(r['mu_' + method])
        mu_gain.append(w * ((y - mw) ** 2 - (y - mr) ** 2))
        raw_dates[r['tp']].append((w, y, b, f))
        names[r['ticker']].append(w * g)
        dates[r['tp']].append(w * g)
        q = r['date'][:4] + 'Q' + str((int(r['date'][5:7]) - 1) // 3 + 1)
        groups[r['ticker'], q].append((w, y, d, l))
        e = bool(int(r['active' + method]) and int(r['activeW'])
                 and Q(r['mu_' + method]) != Q(r['mu_W']))
        counts['eligible_rows'] += e
        if e:
            elig.append(w * g)
            eligible_inputs.append(item)
        counts['changed_rows'] += f != b
        if e and f != b:
            eligible_names.add(r['ticker'])
        if f != b:
            changed.append(w * g)
            side = 'up' if f > b else 'down'
            counts[side] += 1
            (up if side == 'up' else down).append(w * g)
            sg = g.sign()
            if sg > 0:
                (good_up if side == 'up' else good_down).append(w * g)
            elif sg < 0:
                (bad_up if side == 'up' else bad_down).append(-w * g)
    pterms, jterms, jexact = [], [], []
    for group in groups.values():
        mass = sum(x[0] for x in group)
        if len({x[0] for x in group}) != 1:
            raise ValueError('nonuniform within-name weight')
        mean_y = sum(x[1] for x in group) / len(group)
        pterms.append(total(w * l for w, y, d, l in group)
                      + total(I.of(w * mean_y * d) for w, y, d, l in group))
        # Covariance exact rational: exact zeros do not depend on log rounding.
        jt = sum(w * (y - mean_y) * d for w, y, d, l in group)
        jterms.append(I.of(jt))
        jexact.append(jt)
    D, P, J = certified_gains(gain_inputs), total(pterms), total(jterms)
    if J.lo <= 0 <= J.hi:
        J = I.of(sum(jexact))
    if D.hi < (P + J).lo or D.lo > (P + J).hi:
        raise ArithmeticError('P+J identity failed')
    name_values = {k: certified_gains(v) for k, v in byname_inputs.items()}
    date_values = {k: certified_gains(v) for k, v in bydate_inputs.items()}
    positive = sum(v.sign() > 0 for k, v in name_values.items() if k in eligible_names)
    gains = [v for v in values if v.sign() > 0]
    harms = [-v for v in values if v.sign() < 0]
    within_terms = []
    within_logs = []
    all_sums = date_sums or {day: (sum(w*y/b for w,y,b,f in items),
                                  sum(w*y/f for w,y,b,f in items))
                             for day,items in raw_dates.items()}
    for day, items in raw_dates.items():
        bw, rw = all_sums[day]
        for w,y,b,f in items:
            ratio = b* bw / (f * rw)
            within_terms.append(w * log_ratio(ratio, Fraction(1), nu.PREC))
            within_logs.append((w,ratio))
    result = {'D': D, 'P': P, 'J': J, 'mse_mu_gain': I.of(sum(mu_gain)),
              'within_gain': evaluate(0,within_logs), 'eligible_gain': certified_gains(eligible_inputs),
              'eligible_names': len(eligible_names), 'winning_names': positive,
              'gain': total(gains), 'harm': total(harms),
              'up_gain': total(good_up), 'up_harm': total(bad_up),
              'down_gain': total(good_down), 'down_harm': total(bad_down),
              'up_net': total(up), 'down_net': total(down), **counts}
    if not name_details:
        return result, name_values, date_values, eligible_names
    details = {}
    for name in name_values:
        subset = [r for r in rows if r['ticker'] == name]
        details[name] = contrast(subset, field, base, method, False, all_sums)[0]
    maxdate = min(date_values)
    for day in sorted(date_values):
        if day == maxdate:
            continue
        a, b = date_values[maxdate], date_values[day]
        if max(abs(b.lo),abs(b.hi)) < min(abs(a.lo),abs(a.hi)):
            continue
        sa, sb = a.sign(), b.sign()
        difference = certified_gains(
            [(sa*w,y,b,f) for w,y,b,f in bydate_inputs[maxdate]] +
            [(-sb*w,y,b,f) for w,y,b,f in bydate_inputs[day]])
        sign = difference.sign()
        if sign < 0 or (sign == 0 and day < maxdate):
            maxdate = day
    result['max_date'] = maxdate
    result['without_max'] = total(v for k, v in date_values.items() if k != maxdate)
    return result, name_values, date_values, eligible_names, details


def positive(x):
    return x.sign() > 0


def checks(c, sr, sw, old):
    return {'available': True, 'eligible_rows': c['eligible_rows'],
            'eligible_names': c['eligible_names'], 'old_positive': positive(old['D']),
            'D_positive': positive(c['D']), 'J_positive': positive(c['J']),
            'eligible_positive': positive(c['eligible_gain']),
            'mse_mu_positive': positive(c['mse_mu_gain']),
            'within_positive': positive(c['within_gain']),
            'names_ge9': c['winning_names'] >= 9}


def serialize(data):
    out = {}
    for key, value in data.items():
        if isinstance(value, I):
            out[key] = value.export()
            out[key + '_lo'], out[key + '_hi'] = value.bounds()
        else:
            out[key] = value
    return out
