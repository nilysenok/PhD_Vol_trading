"""Eleven registered signals, with explicit before/after right rotation."""
from fractions import Fraction as F
from mpmath import iv
from portable import I,frac,bounds

MENU=['B','X','Q0','D','C','DC','DN','U','UP','UV','UC','UN','S','SM','SF','SG','SN']
POLICIES=['D','C','DC','U','UP','UV','UC','S','SM','SF','SG']
COMPLEMENT={'DN':'D','UN':'U','SN':'S'}


def builders(b,x,mu,errors,market,loadings,ready_d=True,ready_s=True):
    g=lambda v:v/(1+abs(v))
    d,u,up,uv=[],[],[],[]
    de,ue,upe=[],[],[]
    for row in errors:
        if not ready_d:
            break
        values=list(map(frac,row))
        assert len(values)==22
        mean=sum(values)/22
        t=[v-mean for v in values]
        variance=sum(v*v for v in t)/22
        pairs=sum((t[i]+t[i+1])**2 for i in range(0,22,2))/22
        ratio=pairs/(2*variance) if variance else F(10,21)
        last=g(values[-1])
        de.append((1+last)/2);ue.append(F(1,2)+last*(1-ratio)/2)
        upe.append(F(1,2)+last*(1-F(10,21))/2)
        d.append(I(de[-1]));u.append(I(ue[-1]));up.append(I(upe[-1]))
        uv.append(I(F(1,2))+I(last)/(2*(1+iv.sqrt(I(variance)))))
    a=[1/frac(v)-1/frac(w) for v,w in zip(b,x)]
    c=[]
    for ai,bv,xv,mv in zip(a,b,x,mu):
        score=I(ai*frac(mv))+iv.log(I(frac(bv)/frac(xv)))
        c.append((1+g(score))/2)
    result={'D':d,'C':c,'DC':d,'U':u,'UP':up,'UV':uv,'UC':u} if ready_d else {}
    beta_g=sum((loadings['S'][i][1] for i in range(17)),I(0))/17
    magnitudes=[abs(I(ai)*beta) for i,ai in enumerate(a)
        for beta in [loadings['S'][i][1],loadings['M'][i][1],loadings['F'][i][1],beta_g]]
    lo=max(bounds(v)[0] for v in magnitudes);hi=max(bounds(v)[1] for v in magnitudes)
    scale=1+2*(I(lo)+iv.mpf([0,1])*(I(hi)-I(lo)))
    for policy,channel in [('S','S'),('SM','M'),('SF','F'),('SG','S')]:
        if not ready_s:
            break
        result[policy]=[I(F(1,2))+I(ai)*(beta_g if policy=='SG' else loadings[channel][i][1])
            *(market[i][channel](iv)-loadings[channel][i][0])/(2*scale) for i,ai in enumerate(a)]
    exact={'D':de,'DC':de[-1:]+de[:-1],'U':ue,'UC':ue[-1:]+ue[:-1],'UP':upe}
    return {p:(value,value[-1:]+value[:-1] if p in ['DC','UC'] else value,exact.get(p)) for p,value in result.items()}
