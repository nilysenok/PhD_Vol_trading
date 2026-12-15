"""Representation budget, never a statistical/model parameter."""
BITS = 8192


def bounded(a, b, operation):
    an, ad = a.numerator.bit_length(), a.denominator.bit_length()
    bn, bd = b.numerator.bit_length(), b.denominator.bit_length()
    if operation == '+':
        return max(an+bd, bn+ad, ad+bd)+1 <= BITS
    if operation == '*':
        return max(an+bn, ad+bd) <= BITS
    return max(an+bd, ad+bn) <= BITS


def positive(value):
    from real import PRECISIONS, evaluate, NumericalStop
    import mpmath as mp
    if value.rational is not None:
        return value.rational > 0
    for precision in PRECISIONS:
        mp.iv.dps = precision
        v = evaluate(value)
        if v.a > 0:
            return True
        if v.b <= 0:
            return False
    raise NumericalStop('positive donor mean not certified')
