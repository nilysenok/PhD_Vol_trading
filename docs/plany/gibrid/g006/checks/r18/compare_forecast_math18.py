"""Rebuild author-issued mu/actions from exported exact coefficients only."""
from fractions import Fraction as Q
import struct
from numeric import binary,difference
from math18 import log64,dot
from compare_tools18 import equal,near,problem,flag,rational


def bits(a,b):return struct.pack('<d',float(a))==struct.pack('<d',float(b))


def prove(r,c,key):
    B,XP,T=(binary(float(r[k]))for k in ('B','XP','T'))
    ready,teacher=flag(r['ready_meta']),flag(r['ready_T'])
    av=[rational(c,'xbar'+str(i))for i in range(3)]+[rational(c,'zbar')]
    xs=[log64(B/rational(c,'C_train'))if ready else None,log64(XP/B),log64(T/XP)]
    for name,x in zip(('x0','x1','b'),xs):
        if x is None:equal(r[name],'',key,name+'_NA')
        elif not bits(r[name],float(x)):problem(key,name,'own_RN64_log_from_author_inputs',x,r[name])
    if not ready:
        mu=[float(B)]*4;pred=eta=None
    else:
        dx=[xs[i]-av[i]for i in range(3)];qbar=rational(c,'qbar')
        b0=[rational(c,'beta0_'+str(i))for i in range(2)]
        br=[rational(c,'betaR_'+str(i))for i in range(3)]
        bj=[rational(c,'betaJ_'+str(i))for i in range(4)]
        gamma=[rational(c,'gamma_'+str(i))for i in range(3)]
        hr=qbar+dot(dx,br)
        if not teacher:hh=[qbar+dot(dx[:2],b0)]*4;pred=eta=None
        else:
            z,zn=binary(float(r['z'])),binary(float(r['z_next']))
            pred=av[3]+dot(dx,gamma);eta=z-pred
            equal(rational(r,'zhat'),pred,key,'exact_exported_zhat');equal(rational(r,'eta'),eta,key,'exact_exported_eta')
            hj=qbar+dot([*dx,z-av[3]],bj);he=qbar+dot([*dx,pred-av[3]],bj);hl=qbar+dot([*dx,zn-av[3]],bj)
            if rational(c,'Varz')>0:
                equal(hj-he,bj[3]*eta,key,'hJ-hE');equal(hj-hl,bj[3]*(z-zn),key,'hJ-hL');hh=[hr,hj,he,hl]
            else:hh=[hr]*4
        mu=[float(B*max(Q(0),h))for h in hh]
    for i,m in enumerate(('R','J','E','L')):
        if not bits(r['mu_'+m],mu[i]):problem(key,'mu_'+m,'RN64_internal_formula',mu[i],r['mu_'+m])
        select='XP'if difference(binary(mu[i]),XP,B).sign()>0 else'B'
        expected=float(XP if select=='XP'else B);clip=float(min(max(binary(mu[i]),min(B,XP)),max(B,XP)))
        equal(r['codeS_'+m],select,key,'codeS_'+m)
        if not bits(r['S_'+m],expected):problem(key,'S_'+m,'internal_action',expected,r['S_'+m])
        if not bits(r['C_'+m],clip):problem(key,'C_'+m,'internal_clip',clip,r['C_'+m])
    if pred is None:
        for k in ('zhat','eta','eta_zero','eta_sign'):equal(r[k],'',key,k+'_NA')
    else:
        near(pred,Q(r['zhat']),key,'zhat_display',forecast=True);near(eta,Q(r['eta']),key,'eta_display',forecast=True)
        equal(flag(r['eta_zero']),eta==0,key,'eta_zero');equal(int(r['eta_sign']),(eta>0)-(eta<0),key,'eta_sign')
