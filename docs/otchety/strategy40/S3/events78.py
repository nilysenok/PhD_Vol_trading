import numpy as np
from diagnose import BASE, a


def episode():
    folder = BASE/'78/01'
    with np.load(folder/'K0.npz') as z:
        control = z['gross']-z['fee']
    dates = a.read_dates()
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            eligible = z['eligible_'+key]
            delta = (z['gross']-z['fee']-control)*100
            rolling = np.convolve(delta,np.ones(21),mode='valid')
            t = np.argmax(rolling)
            print(key,eligible.sum(),eligible.size,round(eligible.mean(),5),
                  eligible[dates<np.datetime64('2019-01-01')].sum(),dates[t],dates[t+20],
                  round(delta.sum()-rolling[t],3))


if __name__=='__main__':
    episode()
