import math
from statistics import pstdev


def score(close,on):
    changes = [math.log(close[i]/close[i-1]) for i in range(44,106)]
    sigma = pstdev(changes)
    strength = math.log(close[-1]/max(close[-84:-21]))/sigma if sigma>1e-12 else 0.
    days = 0
    hurdle = max(close[-105:-42])
    for p in close[-42:]:
        days = days+1 if p>hurdle else 0
    slope = math.log(min(close[-21:])/min(close[-42:-21]))/21
    return strength,days,slope if close[-1]>close[-22] else 0.
