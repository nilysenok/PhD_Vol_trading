"""Independent exact Gaussian elimination for fixed λ4 RETURN ridge."""
from fractions import Fraction
from c109_independent_fit import _integers, _matrix, round_even_ratio


def _vector(row):
    return [1]+[2*b-7 for b in row]


def _solve(matrix,rhs):
    a=[[Fraction(v) for v in row]+[Fraction(y)] for row,y in zip(matrix,rhs)]
    n=len(rhs)
    for j in range(n):
        pivot=next((k for k in range(j,n) if a[k][j]),None)
        if pivot is None:
            raise ValueError('singular ridge matrix')
        a[j],a[pivot]=a[pivot],a[j]
        divisor=a[j][j];a[j]=[v/divisor for v in a[j]]
        for i in range(n):
            if i==j:
                continue
            factor=a[i][j]
            a[i]=[u-factor*v for u,v in zip(a[i],a[j])]
    return [row[-1] for row in a]


def fit_ridge(X_bins,target_ticks):
    x=_matrix(X_bins);y=_integers(target_ticks)
    if not y or len(x)!=len(y):
        raise ValueError('nonempty aligned ridge rows required')
    vectors=[_vector(row) for row in x];n=len(y)
    matrix=[[sum(v[i]*v[j] for v in vectors)+(4*n if i==j and i else 0)
             for j in range(9)] for i in range(9)]
    rhs=[sum(v[j]*t for v,t in zip(vectors,y)) for j in range(9)]
    coefficients=_solve(matrix,rhs)
    fitted=[sum((c*v for c,v in zip(coefficients,row)),Fraction()) for row in vectors]
    return dict(n=n,kind='ridge',lam=4,matrix=matrix,rhs=rhs,
        train_predictions=[round_even_ratio(v.numerator,v.denominator) for v in fitted],
        coefficients=[[str(c.numerator),str(c.denominator)] for c in coefficients])


def predict_fraction(model,X_bins):
    beta=[Fraction(int(n),int(d)) for n,d in model['coefficients']]
    if len(beta)!=9:
        raise ValueError('nine coefficients required')
    return [sum((c*v for c,v in zip(beta,_vector(row))),Fraction())
            for row in _matrix(X_bins)]


def predict_ridge(model,X_bins):
    return [round_even_ratio(v.numerator,v.denominator)
            for v in predict_fraction(model,X_bins)]
