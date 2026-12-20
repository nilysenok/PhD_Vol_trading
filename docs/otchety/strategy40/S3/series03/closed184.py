"""Count closed episodes by actual sale date, keeping the open edge separate."""
from read3 import load,table,a
import sys
import numpy as np


def describe(n):
    x = load(n,fields=['trades','gross','fee','rights','ranking','main_fills'])
    dates = a.read_dates()
    start = len(x['H']['rights'])-9*len(dates)
    def amounts(k):
        rows = x[k]['trades']
        np.testing.assert_allclose(rows[:,3].sum(),100*(x[k]['gross']-x[k]['fee']).sum(),rtol=0,atol=1e-8)
        sales = rows[rows[:,4]==0]
        names = sales[:,0].astype(int)
        times = sales[:,2].astype(int)
        assert np.all(x[k]['main_fills'][times,names]<0)
        return np.array([sales[a.rubrics(dates)[h][(times-start)//9],3].sum() for h in ('h1','h2')])
    output = []
    for k,ref in zip('ABC','DEF'):
        for other in ['K0','K1','H',ref]:
            output.append([k,other,*(amounts(k)-amounts(other)).round(4)])
    print(table(['Идея','Пара','По продажам 2015–18','По продажам 2019–21'],output))
    if n==184:
        b,e = (x[k]['rights'][::9][-len(dates):] for k in 'BE')
        prior = (b[:-1]==e[:-1]).all(1)
        now = (b[1:]!=e[1:]).any(1)
        contests = x['H']['ranking'][1:]
        counts = [(prior&now&contests&a.rubrics(dates)[h][1:]).sum() for h in ('h1','h2')]
        print(f'\nРазный первый шаг B и E на одинаковом прежнем составе в даты H — {counts[0]} и {counts[1]}.')


if __name__=='__main__':
    describe(int(sys.argv[1]))
