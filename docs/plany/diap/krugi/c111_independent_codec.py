"""Independent exact scalar metadata roundtrips; no author or pandas IO."""
from fractions import Fraction
from c111_independent_models import DataError, decimal, Forecast
from c111_independent_policy import Scores
from c111_independent_state import State


def pack_fraction(value):
    if type(value) is not Fraction:
        raise DataError('Fraction required')
    return {'numerator': str(value.numerator), 'denominator': str(value.denominator)}


def unpack_fraction(value):
    if type(value) is not dict or set(value) != {'numerator', 'denominator'}:
        raise DataError('Exact fraction schema required')
    numerator, denominator = decimal(value['numerator']), decimal(value['denominator'])
    if denominator <= 0:
        raise DataError('Positive denominator required')
    result = Fraction(numerator, denominator)
    if pack_fraction(result) != value:
        raise DataError('Fraction must already be reduced and canonical')
    return result


def pack_scores(scores):
    return {name: pack_fraction(getattr(scores, name))
            for name in ('r', 'tau', 'J', 'q', 'R', 'D', 'theta', 'goal')}


def unpack_scores(payload):
    fields = ('r', 'tau', 'J', 'q', 'R', 'D', 'theta', 'goal')
    if type(payload) is not dict or set(payload) != set(fields):
        raise DataError('Exact score fields required')
    values = {name: unpack_fraction(payload[name]) for name in fields}
    if (values['goal'] not in (Fraction(289, 500), Fraction(307, 500))
            or not 0 <= values['r'] <= 1 or values['tau'] != min(values['r'], values['goal'])
            or not 0 <= values['q'] <= 1 or not 0 <= values['R'] <= 1):
        raise DataError('Invalid score metadata')
    if (not -values['tau'] <= values['J'] <= 1-values['tau']
            or not -values['r'] <= values['D'] <= 1-values['r']
            or not 0 <= values['J']-values['D'] <= values['r']-values['tau']):
        raise DataError('Invalid prefix expectation identities')
    return Scores(**values)


def pack_state(state):
    return {'version': 'C111-independent-state-v1', 'days': [dict(policy=d.policy,
        ticker=d.ticker, day=d.day.isoformat(), net=pack_number(d.net), exposure=pack_number(d.exposure),
        available_at=d.available.isoformat()) for d in state.days]}


def unpack_state(payload):
    if type(payload) is not dict or set(payload) != {'version', 'days'} or payload['version'] != 'C111-independent-state-v1':
        raise DataError('Unexpected state schema')
    state = State()
    for row in payload['days']:
        if set(row) != {'policy', 'ticker', 'day', 'net', 'exposure', 'available_at'}:
            raise DataError('Unexpected day schema')
        try:
            n, e = unpack_number(row['net']), unpack_number(row['exposure'])
        except (ValueError, TypeError) as error:
            raise DataError('Exact float hexadecimal representation required') from error
        state = state.add(row['policy'], row['ticker'], row['day'], n, e, row['available_at'])
    if pack_state(state) != payload:
        raise DataError('State canonical roundtrip differs')
    return state


def pack_number(value):
    if type(value) is int:
        return {'type': 'int', 'value': str(value)}
    if type(value) is Fraction:
        return {'type': 'fraction', 'value': pack_fraction(value)}
    if type(value) is float:
        return {'type': 'float64', 'value': value.hex()}
    raise DataError('Unsupported scalar')


def unpack_number(payload):
    if type(payload) is not dict or set(payload) != {'type', 'value'}:
        raise DataError('Exact scalar schema required')
    kind, value = payload['type'], payload['value']
    if kind == 'int':
        return decimal(value)
    if kind == 'fraction':
        return unpack_fraction(value)
    if kind == 'float64' and type(value) is str:
        result = float.fromhex(value)
        if result.hex() == value:
            return result
    raise DataError('Noncanonical scalar')
