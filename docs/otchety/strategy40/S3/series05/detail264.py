"""Descriptive decomposition of the signed 264 result, independent of panel access."""
import numpy as np
from tables5 import load


def examine():
    fields = ['months','rights','main_G','main_C','main_fills','main_held',
              'main_orders','main_P','main_reasons']
    x = load(264,fields=fields)
    m = x['C']['months']
    assert np.array_equal(np.unique(m[-1765:]),np.arange(540,624))
    for k in ('A','C','J'):
        r = x[k]['main_reasons']
        mark = np.argwhere(r==5)
        print(k,'carried',len(mark),[(int(m[i]),int(j)) for i,j in mark])
    for key in fields[1:-1]:
        np.testing.assert_array_equal(x['C'][key],x['D'][key])
    def net(v):
        return 100/17*(x[v]['main_G']-x[v]['main_C'])
    for k in ('A','C'):
        for ref in ('K0','K1','H'):
            for start,end in ((540,588),(588,624)):
                values = net(k)-net(ref)
                bymonth = np.array([values[m==v].sum() for v in range(start,end)])
                removed = int(np.argmax(bymonth))+start
                focus = 561 if start==540 else 620
                print(k,ref,start,int((bymonth>1e-10).sum()),int((bymonth<-1e-10).sum()),
                      *np.round([bymonth.sum(),bymonth.max(),bymonth.sum()-bymonth.max(),
                                 bymonth.sum()-bymonth[focus-start]],5),removed)
    print('sales at first daily bar')
    first = np.r_[False,m[1:]!=m[:-1]]&(m>=540)
    for k in ('K0','K1','H','E','A','B','C','D','J'):
        f = x[k]['main_fills'].reshape(-1,9,17)
        print(k,int((f[first,0]<0).sum()),int((f[first]>0).sum()))


if __name__=='__main__':
    examine()
