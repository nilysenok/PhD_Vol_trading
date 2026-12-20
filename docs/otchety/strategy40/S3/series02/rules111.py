"""One ledger of actual sales per symbol. Enforce eligibility at each new order."""
import numpy as np
import author70


def allow(g,key,i,j,deal):
    if deal is None:
        return True
    buy,entry,sell,exit_ = deal
    if g['month'][i]!=g['month'][exit_]:
        return True
    if key=='H':
        return False
    c = g['c'][:,j]
    if key=='A':
        return c[i]>=c[sell]
    if key=='B':
        highs = g['h'][sell:i+1,j]
        gap = ~g['k'][sell:i+1,j] & np.isfinite(highs)
        return c[sell]>=c[buy] or (gap.any() and c[i]>highs[gap].max())
    if np.isfinite(c[entry:exit_]).sum()>45:
        return True
    los = g['l'][:(i+1)//9*9,j].reshape(-1,9)
    lows = los[np.isfinite(los).all(1)].min(1)
    return len(lows)>=2 and lows[-1]>lows[-2]


def queue(g,key):
    class Memory(author70._Queue):
        def __init__(self,count):
            super().__init__(count)
            self.purchase = {}
            self.entered = {}
            self.sale = {}
            self.deal = {}

        def opening(self,idx,price,right,fills):
            super().opening(idx,price,right,fills)
            for j in np.nonzero(fills)[0]:
                if fills[j]>0:
                    self.entered[j] = idx
                    self.sale.pop(j,None)
                elif j in self.sale and right[j]:
                    self.deal[j] = self.purchase[j],self.entered[j],self.sale[j],idx
                else:
                    self.deal.pop(j,None)

        def close(self,idx,valid,state,right,entry,exit_,orders):
            super().close(idx,valid,state,right,entry,exit_,orders)
            for j in np.nonzero(orders)[0]:
                if orders[j]<0:
                    if right[j]:
                        self.sale[j] = idx
                elif allow(g,key,idx,j,self.deal.get(j)):
                    self.purchase[j] = idx
                else:
                    orders[j] = 0
                    self.buy_at[j] = -1
    return Memory


def model(g,key):
    x = np.zeros_like(g['k'])
    for j in range(x.shape[1]):
        buy = deal = None
        for i in range(len(x)):
            if not g['right'][i,j]:
                buy = deal = None
            elif np.isfinite(g['o'][i,j]):
                if not g['k'][i,j] and buy is not None:
                    deal = buy,buy,i,i
                    buy = None
                if g['k'][i,j] and buy is None and allow(g,key,i,j,deal):
                    buy = i
            x[i,j] = buy is not None
    return x
