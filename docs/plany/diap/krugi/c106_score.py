"""Global calendar score from whole closed shadow labels; no mark or fit."""
import math
import pandas as pd


def normalized_campaigns(table, expert):
    if table is None or table.empty:
        return []
    records = []
    for row in table.to_dict('records'):
        entry = row.get('entry_time', row.get('entry'))
        exit_time = row.get('exit_time', row.get('exit'))
        if pd.isna(exit_time) or pd.isna(entry) or pd.Timestamp(entry).year < 2014:
            continue
        record = dict(row, expert=expert, entry_time=pd.Timestamp(entry),
                      exit_time=pd.Timestamp(exit_time), signal_time=pd.Timestamp(row['signal_time']))
        records.append(record)
    return records


def campaign_score(row):
    entry, exit_price, fees = float(row['entry_price']), float(row['exit_price']), float(row['fees'])
    if not all(math.isfinite(x) for x in (entry, exit_price, fees)) or min(entry, exit_price) <= 0 or fees < 0:
        raise ValueError('Invalid available closed campaign price/fees')
    score = math.log(exit_price/entry)-fees
    if not math.isfinite(score):
        raise ValueError('Nonfinite available closed score')
    if 'score' in row and float(row['score']) != score:
        raise ValueError('Persisted score differs from actual price/fee formula')
    return score


def alpha_days(expert1_campaigns, expert2_campaigns, dates, beta=1.):
    if beta not in (.5, 1., 2., 0.):
        raise ValueError('Unregistered beta')
    records = normalized_campaigns(expert1_campaigns, 1)+normalized_campaigns(expert2_campaigns, 2)
    records.sort(key=lambda r: (r['exit_time'], r['expert'], str(r['ticker']), r['signal_time']))
    result, totals, identifiers, pointer = [], {1: 0., 2: 0.}, {1: [], 2: []}, 0
    for day in sorted(set(pd.Timestamp(d).normalize() for d in dates)):
        while pointer < len(records) and records[pointer]['exit_time'] < day:
            row = records[pointer]
            totals[row['expert']] = float(totals[row['expert']]+campaign_score(row))
            identifiers[row['expert']].append(row.get('execution_id', row.get('campaign_id')))
            pointer += 1
        g1, g2 = totals[1]/17., totals[2]/17.
        values = [0., beta*g1, beta*g2]
        if not all(math.isfinite(x) for x in values):
            raise ValueError('Nonfinite aggregate score')
        maximum = max(values)
        exponent = [math.exp(x-maximum) for x in values]
        denominator = (exponent[0]+exponent[1])+exponent[2]
        alpha = [x/denominator for x in exponent]
        result.append(dict(day=day, cutoff=day, G1=g1, G2=g2,
            a0=alpha[0], a1=alpha[1], a2=alpha[2], n1=len(identifiers[1]),
            n2=len(identifiers[2]), selected1=list(identifiers[1]), selected2=list(identifiers[2])))
    return pd.DataFrame(result)
