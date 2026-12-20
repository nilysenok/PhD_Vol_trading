from math import log
from statistics import mean


def score(close,on):
    gradient = []
    for i in range(21,127,21):
        block = [log(x) for x in close[i-21:i+1]]
        gradient.append(sum((v-mean(block))*(t-10.5) for t,v in enumerate(block))/885.5)
    positive = sum(int(close[j]>close[j-7]) for j in range(7,127,7))
    return sorted(gradient)[1],positive/18 if on else 0.,log(close[-1]/max(close[-22],close[0]))
