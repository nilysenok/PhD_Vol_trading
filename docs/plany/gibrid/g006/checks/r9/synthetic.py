from audit import *
M=np.array([[0.,1.],[1.,0.]])
w=np.array([.5,.5]);ix=np.zeros(2,int)
bsc=1+.2*math.log2(.2)+.8*math.log2(.8)
m,c,rows=search(M,w,ix,.2)
assert m['lower']<=bsc<=m['upper'] and m['gap']<1e-5
mdup,_,_=search(np.repeat(M,2,axis=1),w,ix,.2)
assert mdup['lower']<=bsc<=mdup['upper']
assert search(M,w,ix,.6)[0]['status']=='constant'
assert search(M+.25,w,ix,.2)[0]['status']=='impossible'
assert search(M,w,ix,0)[0]['status']=='boundary'
names=np.array([0,1])
assert search(M,w,names,.2)[0]['status']=='constant'
L=np.vstack([M,M*0]);u=np.repeat([0,1],2);ww=np.full(4,.25)
m2,c2,_=search(L,ww,u,.1)
assert m2['lower']<=.5*bsc<=m2['upper'] and m2['gap']<1e-5
assert search(M[:,[1,0]],w,ix,.2)[0]['lower']<=bsc
assert search(np.stack([M[0],M[1,::-1]]),w,ix,.2)[0]['status']=='constant'
f=np.array([[4.,1.,1.],[2.,2.,2.],[1.,4.,2.]])
np.testing.assert_array_equal(actions(f,'grid'),[[1,1,0],[0,0,0],[0,2,1]])
np.testing.assert_array_equal(actions(f,'rank'),[[1,2,0],[0,1,2],[0,2,1]])
assert np.array_equal(actions(f,'index'),np.tile(np.arange(3),(3,1)))
for row in rows:
    a=c['loga'][row['step']]
    assert ((w*2**a)@np.exp2(-row['s']*M)<=1-1.e-10).all()
    assert row['dual']<=bsc
print('PASS BSC, duplicates, zero-width, true tie, row permutation, grouped common budget, boundaries, all dual columns')
print('PASS R9 synthetic')
