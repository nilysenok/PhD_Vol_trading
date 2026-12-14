"""Descriptive pre-trade facts, 131 training positions only."""
from control import Fixed,np,pd,T


def hours():
    f=Fixed()
    frames=[]
    for j,t in enumerate(T):
        b=f.m.bars["H1"][t]
        x=f.base[t]
        p=np.r_[0,x[:-1]]
        g=np.r_[0,np.log(b.o[1:]/b.c[:-1])]
        k=f.labels[t].astype('datetime64[h]').astype(int)%24
        z=pd.DataFrame(dict(half=np.where(b.day.astype('datetime64[Y]').astype(int)>=49,2,1),
                hour=k,inter=p*g*100/3,intra=p*np.log(b.c/b.o)*100/3,dv=p*np.log1p(b.div/b.c)*100/3,
                active=p,ticker=t,month=b.day.astype("datetime64[M]"),
                buys=(p==0)&(x>0),gap_start=(p==0)&(x>0)&(k==10)&(b.o>f.signal[t][1])))
        frames.append(z)
    a=pd.concat(frames)
    return a.groupby(['half','hour'])[['inter','intra','dv','active','buys','gap_start']].sum()


if __name__=='__main__':print(hours().to_csv(),end='')
