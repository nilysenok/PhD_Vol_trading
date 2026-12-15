from core790 import *
def sample(d,r,L,y):
 p=2*r*r;Q=2*r*r
 flag,m,R,C=daily(Q,[r,r],L)
 assert flag and C==round(F(22*unit*p,L))
 return response((L,m,R,C,p),d,d+1,d+3,1.,y)
d=np.datetime64('2015-03-01')
rows=[sample(d,1000000,10**20,1.),sample(d+3,2000000,10**22,.5)]
a=person(rows)
assert a[0][1]<0<a[1][1]
print('PASS',a[0][1],a[1][1])
