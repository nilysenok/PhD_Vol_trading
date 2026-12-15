"""Independent exact M17 accounting on in-memory, previously frozen rows."""
from collections import defaultdict
from fractions import Fraction as Q
from math import sqrt
from numeric import Expression as E, binary, loss, difference
from kernel import METHODS, MENUS


def total(values):
    return sum(values, E())


def positive(x):
    return (x if isinstance(x, E) else E(x)).sign() > 0


def quarter(day):
    return day[:4] + 'Q' + str((int(day[5:7]) - 1) // 3 + 1)


def validate(rows):
    keys = [(r['ticker'], r['date']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate query')
    for r in rows:
        if r['y'] <= 0 or r['weight'] <= 0 or r['tp'] <= r['date']:
            raise ValueError('invalid evaluation row')
    names = sorted({r['ticker'] for r in rows})
    for name in names:
        rr = [r for r in rows if r['ticker'] == name]
        if any(r['weight'] != Q(1, len(names) * len(rr)) for r in rr):
            raise ValueError('invalid M17 weights')
    return names


def level(rows, menu, method):
    by_date = defaultdict(list)
    for r in rows:
        by_date[r['tp']].append(r)
    zbar = {v: sum(r['weight'] * r['y'] / binary(r['pred'][menu][method]) for r in rr)
            / sum(r['weight'] for r in rr) for v, rr in by_date.items()}
    items, names = [], defaultdict(lambda: defaultdict(lambda: E()))
    mse = mae = mse_mu = Q(0)
    day = within = E()
    for r in rows:
        w, y = r['weight'], r['y']
        f, m = binary(r['pred'][menu][method]), binary(r['mu'][method])
        lv = w * loss(y, f)
        ld = w * loss(zbar[r['tp']], 1)
        zb = zbar[r['tp']]
        li = w * E.terms(y / f / zb - 1, [(y, -1), (f, 1), (zb, 1)])
        items.append(lv)
        day += ld
        within += li
        a, b, c = w * (y - f) ** 2, w * abs(y - f), w * (y - m) ** 2
        mse += a
        mae += b
        mse_mu += c
        for key, value in [('m17', lv), ('day', ld), ('within', li),
                           ('mse', E(a)), ('mae', E(b)), ('mse_mu', E(c))]:
            names[r['ticker']][key] += value
    result = dict(m17=total(items), day=day, within=within, mse=E(mse),
                  rmse=sqrt(float(mse)), mae=E(mae), mse_mu=E(mse_mu))
    assert (result['m17'] - day - within).sign() == 0
    return result, names


def contrast(rows, menu, method, levels):
    by_group, by_date = defaultdict(list), defaultdict(lambda: E())
    names = defaultdict(lambda: E())
    counts = dict(eligible_rows=0, changed_rows=0, increases=0, decreases=0,
                  false_increases=0, false_decreases=0)
    eligible_names = set()
    gain = harm = eligible_gain = E()
    increase_gain = decrease_gain = false_increase_gain = false_decrease_gain = E()
    for r in rows:
        proposed, control = r['pred'][menu][method], r['pred'][menu]['W']
        delta = difference(r['y'], binary(proposed), binary(control)) * r['weight']
        by_date[r['tp']] += delta
        names[r['ticker']] += delta
        by_group[r['ticker'], quarter(r['date'])].append(r)
        s = delta.sign()
        if s > 0:
            gain += delta
        if s < 0:
            harm -= delta
        eligible = r['active'][method] and r['active']['W'] and r['mu'][method] != r['mu']['W']
        changed = proposed != control
        counts['eligible_rows'] += int(eligible)
        counts['changed_rows'] += int(changed)
        if eligible:
            eligible_gain += delta
        if eligible and changed:
            eligible_names.add(r['ticker'])
        if proposed > control:
            counts['increases'] += 1
            increase_gain += delta
            if s < 0:
                counts['false_increases'] += 1
                false_increase_gain += delta
        if proposed < control:
            counts['decreases'] += 1
            decrease_gain += delta
            if s < 0:
                counts['false_decreases'] += 1
                false_decrease_gain += delta
    jterms, price = [], E()
    for rr in by_group.values():
        mean_y = sum(r['y'] for r in rr) / len(rr)
        for r in rr:
            a = binary(r['pred'][menu][method])
            b = binary(r['pred'][menu]['W'])
            jterms.append(r['weight'] * (r['y'] - mean_y) * (1 / b - 1 / a))
            price += difference(mean_y, a, b) * r['weight']
    d = sum(names.values(), E())
    jacobian = E(parts=jterms)
    assert (d - price - jacobian).sign() == 0
    big_date, big_value = None, E()
    for date, value in sorted(by_date.items()):
        absolute = value if value.sign() >= 0 else -value
        if big_date is None or (absolute - big_value).sign() > 0:
            big_date, big_value = date, absolute
    absolute_sum = total(x if x.sign() >= 0 else -x for x in by_date.values())
    result = dict(m17=d, P=price, J=jacobian, eligible_gain=eligible_gain,
                  eligible_names=len(eligible_names), wins=sum(positive(names[i]) for i in eligible_names),
                  gain=gain, harm=harm, largest_date=big_date,
                  without_largest=d - by_date[big_date] if big_date else E(),
                  concentration=big_value.number() / absolute_sum.number() if positive(absolute_sum) else None,
                  increase_gain=increase_gain, decrease_gain=decrease_gain,
                  false_increase_gain=false_increase_gain, false_decrease_gain=false_decrease_gain,
                  **counts)
    for field in ('day', 'within', 'mse', 'mae', 'mse_mu'):
        result[field] = levels[menu, 'W'][field] - levels[menu, method][field]
    result['rmse'] = levels[menu, 'W']['rmse'] - levels[menu, method]['rmse']
    assert (result['m17'] - gain + harm).sign() == 0
    return result, names, by_date


def block(rows):
    names = validate(rows)
    if not rows:
        return {}, {}, {}, {}
    levels, per_name = {}, {}
    for menu in MENUS:
        for r in METHODS:
            levels[menu, r], per_name[menu, r] = level(rows, menu, r)
    contrasts, details = {}, {}
    for menu in MENUS:
        for r in METHODS[1:]:
            contrasts[menu, r], ni, dt = contrast(rows, menu, r, levels)
            details[menu, r] = ni, dt
    return levels, contrasts, details, per_name
