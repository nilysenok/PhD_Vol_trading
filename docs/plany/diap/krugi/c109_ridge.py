"""Nine-coefficient exact C109 ridge, independently replayable rational LDL."""
from fractions import Fraction
from c107_models import validated_bins
from c109_models import exact_vector, round_even_ratio


def encode(value):
    value = Fraction(value)
    return [str(value.numerator), str(value.denominator)]


def decode(value):
    if (not isinstance(value, list) or len(value) != 2 or
            any(not isinstance(x, str) or str(int(x)) != x for x in value)):
        raise ValueError('Expected canonical decimal numerator/denominator')
    numerator, denominator = map(int, value)
    if denominator <= 0:
        raise ValueError('Expected positive rational denominator')
    result = Fraction(numerator, denominator)
    if encode(result) != value:
        raise ValueError('Rational model field is not reduced')
    return result


def moments(bins, target):
    matrix, rhs = [[0]*9 for _ in range(9)], [0]*9
    for row, y in zip(bins, target):
        vector = [1]+[2*int(b)-7 for b in row]
        for i in range(9):
            rhs[i] += vector[i]*int(y)
            for j in range(9):
                matrix[i][j] += vector[i]*vector[j]
    for j in range(1, 9):
        matrix[j][j] += 4*len(bins)
    return matrix, rhs


def solve_ldl(matrix, rhs):
    lower = [[Fraction(int(i == j)) for j in range(9)] for i in range(9)]
    diagonal = []
    for j in range(9):
        pivot = Fraction(matrix[j][j])-sum(lower[j][k]**2*diagonal[k] for k in range(j))
        if pivot <= 0:
            raise ValueError('Nonpositive C109 exact ridge pivot')
        diagonal.append(pivot)
        for i in range(j+1, 9):
            lower[i][j] = (Fraction(matrix[i][j])-
                sum(lower[i][k]*lower[j][k]*diagonal[k] for k in range(j)))/pivot
    z = []
    for i in range(9):
        z.append(Fraction(rhs[i])-sum(lower[i][j]*z[j] for j in range(i)))
    scaled = [z[i]/diagonal[i] for i in range(9)]
    result = [Fraction(0)]*9
    for i in range(8, -1, -1):
        result[i] = scaled[i]-sum(lower[j][i]*result[j] for j in range(i+1, 9))
    return result, lower, diagonal


def fit_ridge(X_bins, targets):
    bins, target = validated_bins(X_bins), exact_vector(targets)
    if not len(bins) or len(bins) != len(target):
        raise ValueError('Nonempty aligned ridge training vectors required')
    matrix, rhs = moments(bins, target)
    coefficients, lower, diagonal = solve_ldl(matrix, rhs)
    model = dict(kind='ridge', n=len(bins), lam=4, coefficients=[encode(x) for x in coefficients],
        matrix=matrix, rhs=rhs, lower=[[encode(x) for x in row] for row in lower],
        diagonal=[encode(x) for x in diagonal])
    model['train_predictions'] = predict_ridge(model, bins)
    return model


def predict_fraction(model, X_bins):
    bins = validated_bins(X_bins)
    if len(model['coefficients']) != 9:
        raise ValueError('Expected exactly nine ridge coefficients')
    coefficients = [decode(x) for x in model['coefficients']]
    return [coefficients[0]+sum(coefficients[j+1]*(2*int(row[j])-7) for j in range(8))
            for row in bins]


def predict_ridge(model, X_bins):
    return [round_even_ratio(x.numerator, x.denominator) for x in predict_fraction(model, X_bins)]
