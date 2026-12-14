"""Role-own frozen110 native source, schema adapter only; no author pipeline."""
import c110_independent_source as native
from c112_independent_schema import frame


def prepare(raw, ticker='T', common_days=None):
    return native.prepare(raw, ticker, common_days)


def generate(context, strategy):
    generated = native.generate(context, strategy)
    records = []
    for row in generated['events'].to_dict('records'):
        reason = {'READY': 'ready', 'WINDOW': 'window', 'COMMON_NOT_READY': 'NO_FEATURE'}
        record = dict(row, strategy=strategy, reason=reason[row['admission_reason']])
        for i in range(4):
            record[f'x{i}'], record[f'b{i}'] = row['X4'][i], row['bins4'][i]
        records.append(record)
    return dict(events=frame('events', records), aux=generated.get('aux', {}))
