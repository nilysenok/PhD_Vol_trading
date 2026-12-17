"""Small independent reverse-mode primitives; no production model imports."""
import numpy as np
from .reference import mm


def reduce_shape(value,shape):
    while value.ndim>len(shape):value=value.sum(axis=0)
    for axis,size in enumerate(shape):
        if size==1 and value.shape[axis]!=1:value=value.sum(axis=axis,keepdims=True)
    return value.reshape(shape)


class Node:
    __array_priority__=1000
    def __init__(self,value,parents=()):
        self.value=np.array(value,dtype=float);self.parents=parents;self.grad=None
        if not np.isfinite(self.value).all():raise ArithmeticError('independent nonfinite operation')
    def __add__(self,other):
        b=asnode(other);return Node(self.value+b.value,((self,lambda g:reduce_shape(g,self.value.shape)),
                                                      (b,lambda g:reduce_shape(g,b.value.shape))))
    __radd__=__add__
    def __neg__(self):return self*(-1.)
    def __sub__(self,other):return self+(-asnode(other))
    def __rsub__(self,other):return asnode(other)+(-self)
    def __mul__(self,other):
        b=asnode(other)
        return Node(self.value*b.value,((self,lambda g:reduce_shape(g*b.value,self.value.shape)),
                                        (b,lambda g:reduce_shape(g*self.value,b.value.shape))))
    __rmul__=__mul__
    def __truediv__(self,other):return self*power(asnode(other),-1)
    def __rtruediv__(self,other):return asnode(other)*power(self,-1)
    def __getitem__(self,index):
        def pull(g):
            value=np.zeros_like(self.value);value[index]+=g;return value
        return Node(self.value[index],((self,pull),))
    @property
    def T(self):return Node(self.value.T,((self,lambda g:g.T),))
    def sum(self):return Node(self.value.sum(),((self,lambda g:np.ones_like(self.value)*g),))
    def backward(self):
        stack=[(self,False)];seen=set();order=[]
        while stack:
            node,exit=stack.pop()
            if exit:order.append(node);continue
            if id(node) in seen:continue
            seen.add(id(node));stack.append((node,True))
            stack.extend((parent,False) for parent,_ in node.parents)
        for node in order:node.grad=np.zeros_like(node.value)
        self.grad=np.ones_like(self.value)
        for node in reversed(order):
            for parent,pull in node.parents:parent.grad+=pull(node.grad)


def asnode(value):return value if isinstance(value,Node) else Node(value)


def power(a,n):
    return Node(a.value**n,((a,lambda g:g*n*a.value**(n-1)),)) if n else Node(np.ones_like(a.value))


def exp(a):
    value=np.exp(a.value);return Node(value,((a,lambda g:g*value),))


def tanh(a):
    value=np.tanh(a.value);return Node(value,((a,lambda g:g*(1-value*value)),))


def product(a,b):
    a,b=asnode(a),asnode(b)
    shapes=(a.value.ndim,b.value.ndim)
    if shapes==(2,2):left,right=lambda g:mm(g,b.value.T),lambda g:mm(a.value.T,g)
    elif shapes==(2,1):left,right=lambda g:np.outer(g,b.value),lambda g:mm(a.value.T,g)
    elif shapes==(1,2):left,right=lambda g:mm(g,b.value.T),lambda g:np.outer(a.value,g)
    else:left,right=lambda g:g*b.value,lambda g:g*a.value
    return Node(mm(a.value,b.value),((a,left),(b,right)))


def diag(a):
    return Node(np.diag(a.value),((a,lambda g:np.diag(g)),))


def concatenate(values):
    values=list(map(asnode,values));ends=np.cumsum([0]+[v.value.size for v in values])
    return Node(np.concatenate([v.value.reshape(-1) for v in values]),
                tuple((v,lambda g,j=j,v=v:g[ends[j]:ends[j+1]].reshape(v.value.shape)) for j,v in enumerate(values)))


def assemble(value,shape,indices):
    answer=np.zeros(shape);answer[indices]=value.value
    return Node(answer,((value,lambda g:g[indices]),))


def spd(a):
    """Only innovation S is factorized/inverted; R/Q have no inverse primitive."""
    factor=np.linalg.cholesky(a.value)
    inverse=np.linalg.solve(factor.T,np.linalg.solve(factor,np.eye(len(factor))))
    logdet=2*np.log(np.diag(factor)).sum()
    return (Node(inverse,((a,lambda g:-mm(mm(inverse.T,g),inverse.T)),)),
            Node(logdet,((a,lambda g:g*inverse.T),)))
