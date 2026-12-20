"""Static check of the three pre-implementation texts. No trading code or data."""
from fractions import Fraction as F
import hashlib
from math import nextafter, inf, log
from pathlib import Path
import subprocess

SHA={
    'CARD07':'aab85a94cf96b2441dda657cca0376e04cd2758d7ff5cee3b020172e1c7f663c',
    'CONTRAST07':'f58caa7fb700b8e15e62a468e047d9557ffe3e3c08ef0d316edd5e8a8f1a741a',
    'POWER07':'9676b49d797c3a29d8a67174897a4db2e02cf80406ebe093c9b828f4f89575ac',
}
COLUMNS='Q AS AU AL AP A BH BL B CO CH C'.split()
CONTROLS={'A':['Q','AS','AU','AL','AP'],'B':['Q','BH','BL'],'C':['Q','CO','CH']}
MATCH={'A':['AS','AP'],'B':['BH','BL'],'C':['CO','CH']}


def docs():
    for key,sha in SHA.items():
        name=f'S6/{key}.md'
        raw=subprocess.check_output(['git','show','924ff05cb:docs/otchety/strategy40/'+name])
        assert hashlib.sha256(raw).hexdigest()==sha and (Path(__file__).resolve().parents[2]/name).read_bytes()==raw


def sample(index):
    i=index-1 if index<=8 else 7
    x=(106 if i&4 else 104)
    h=(110 if i&2 else 109)
    prices=([94,x,98,102] if i&1 else [94,98,x,102])+[96,104,101,103]
    if index==9:
        prices[0]=96
    elif index in (15,16):
        prices[5:7]=[index+84,104]
    elif index==17:
        prices[:4]=[106,94,102,98]
    pre=[[a,a,a,a,1] for a in (90,110,100,100,100,100)]
    pre[0][4]={10:5,11:7}.get(index,1)
    bars=[[100,max(100,c),min(100,c),c,1] for c in prices]
    bars[0][1:3]=[112 if index==14 else h,{12:90,13:91}.get(index,89)]
    bars[4][1:3]=[110,90]
    return pre+bars+[[103,112,102,111,1]]


def ohlcv(rows):
    return rows[0][0],max(k[1] for k in rows),min(k[2] for k in rows),rows[-1][3],sum(k[4] for k in rows)


def features(bars):
    assert len(bars)==15 and all(0<l<=min(o,c)<=max(o,c)<=h and v>0 for o,h,l,c,v in bars)
    w=sum(v*(F(h)+F(l)+F(c)) for _,h,l,c,v in bars[:6])/(3*sum(k[4] for k in bars[:6]))
    p,q=bars[6:10],bars[10:14]
    a,b=([k[3] for k in r] for r in (p,q))
    _,h,l,_,_=ohlcv(p)
    _,g,m,t,_=ohlcv(q)
    c=bars[14][3]
    assert g>m
    ready=c>g
    up=max(a)>max(b)
    down=min(a)<min(b)
    both=min(a)<w<max(a) and min(b)<w<max(b)
    narrow=max(b)-min(b)<max(a)-min(a)
    bottom=m>l
    top=h==g
    f=sum(k>w for k in a)==sum(k<w for k in a)==2 and b[0]<w<t
    alt=all((x-w)*(y-w)<0 for x,y in zip(a,a[1:]))
    hold=min(b[1:3])>w
    rules=[True,both and narrow,both and up,both and down,up and down,both and up and down,
           top,bottom,top and bottom,f and alt,f and hold,f and alt and hold]
    return {key for key,v in zip(COLUMNS,rules) if ready and v},w,(2*t>g+m,2*(c-g)>g-m)


def independent():
    base=sample(8)
    def replace_one(i,j,v,from_no=8):
        other=sample(from_no)
        other[i][j]=v
        return other,features(other)
    yes=features(base)[0]
    # One change, leaving the other OHLC observations intact.
    for i,j,v,r in [(7,3,104,'A'),(6,1,109.5,'B'),(6,1,110.5,'B'),(10,2,89,'B'),
                    (11,3,100,'C')]:
        other,(books,w,cell)=replace_one(i,j,v)
        assert books&set('ABC')==set('ABC')-{r}
        assert ohlcv(other[6:14])==ohlcv(base[6:14]) or v==110.5
        if r!='B':
            assert ohlcv(other[6:10])==ohlcv(base[6:10])
            assert ohlcv(other[10:14])==ohlcv(base[10:14])
        assert w==100 and cell==(True,False)
        if v==110.5:
            assert other[14][3]>other[6][1] and 'BL' in books and 'BH' not in books
    for target in (-inf,inf):
        _,(books,_,_)=replace_one(6,1,nextafter(110.,target))
        assert books==yes-{'B','BH'}
    for v in (110,nextafter(110.,inf)):
        _,(books,_,_)=replace_one(14,3,v)
        assert bool(books)==(v>110)
    for h in (93,nextafter(90.,inf)):
        _,(books,w,_)=replace_one(0,1,h,10)
        assert w==96+(F(h)-90)/6 and w>96 and (float(w)==96)==(h!=93)
        assert books&set('ABC')=={'A','B'}
    for v in (96,98,99,100,101,104):
        h=90+6*(v-96)
        for up in (h,nextafter(float(h),inf)):
            _,(books,w,_)=replace_one(0,1,up,10)
            assert w==96+(F(up)-90)/6
            assert ('A' in books)==(96<w<104)
            assert ('C' in books)==(98<w<101)
            assert 'B' in books
    assert features(sample(10))[1]==96 and features(sample(11))[1]==95
    for out in (111.72,112,112.28):
        price=10000*log(out/112)
        print(f'{out}: {price:.6f} gross, {price-10:.6f} net bp')


def panel():
    bars=[sample(k) for k in range(1,18)]
    sig=[features(k)[0] for k in bars]
    assert all(features(k)[2]==(True,False) for k in bars)
    assert [sum((4>>i) for i,s in enumerate('ABC') if s in y) for y in sig]==[*range(8),3,2,2,5,5,5,6,6,7]
    assert len({ohlcv(k[6:14]) for k in bars[:8]})==1
    assert len({(ohlcv(k[6:10]),ohlcv(k[10:14])) for k in bars[:8]})==2
    assert all(len({tuple(z in sig[i] for z in 'AC') for i in range(8)
                    if bars[i][6][1]==h})==4 for h in (109,110))
    assert [sum(z in y for y in sig) for z in COLUMNS]==[17,15,11,14,12,10,12,15,10,11,13,9]
    assert len({tuple(z in y for y in sig) for z in COLUMNS})==12
    mass=[]
    for a,controls in CONTROLS.items():
        for b in controls:
            assert all(a not in y or b in y for y in sig)
            left=sum(a in y for y in sig)
            right=sum(b in y and a not in y for y in sig)
            assert left*right>0
            if b in MATCH[a]:
                mass.append(min(left,right))
    assert mass==[5,2,2,5,2,4]
    print('m',mass)
    for years in (4,3):
        data=[(i,j,(j+k)%17) for i in range(years) for j in range(17) for k in range(17)]
        for gone in (*range(17),None):
            rows=[(17*i+j,sig[k]) for i,j,k in data if (k-j)%17!=gone]
            for a,controls in CONTROLS.items():
                for b in controls:
                    for side in (True,False):
                        hits={d for d,y in rows if b in y and (a in y)==side}
                        assert len(hits)>=years*(17 if gone is None or b in MATCH[a] else 16)
    groups=[len(v)*16+2+4+16 for v in CONTROLS.values()]
    signs=[(2*len(v)+1)*4+2+16+16 for v in CONTROLS.values()]
    assert groups==[102,70,70] and signs==[78,62,62]
    print('groups',sum(groups),'signs',sum(signs),'D x 2',12*(2+34+7))


if __name__=='__main__':
    docs()
    panel()
    independent()
