from common import *

def r62(f,case):
    def edit(v,b,day,i,k,j,t):
        active=True
        for z in range(i+1,k):
            if not active:
                active=b.c[z]>f.signal[t][1][z]
            elif z+1==len(day) or day[z]!=day[z+1]:
                if case=='A':stop=b.c[z]<min(b.c[z-50:z])
                elif case=='B':stop=b.c[z]<min(b.c[z-5:z]) and b.c[z]<(f.signal[t][1][z]+f.signal[t][2][z])/2
                else:stop=b.c[z]<min(b.o[z-50:z])
                active=not stop
            v[z]=float(active)
    return episodes(f,edit)
