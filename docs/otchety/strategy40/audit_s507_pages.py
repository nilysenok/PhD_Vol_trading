"""Cross-check only released pages, without reading the archives, books or original bars."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent/'S5'
LOGS=[
    ('cc330ae91','audit07/tables_R_01','4f3b1c5642f74788fdcebcdd365a3f9213cc2e62b00dfcf2e55459438536928a',9),
    ('8fea399ca','narrative07/narrative01','021718fcbe813db11ca7901b6ef98e9c000f1731cf8c861c8b53864c6fda011f',4),
    ('0ff53783f','risk07/risk01','a444cf2482c3cc15c90be665fdbc3bc4fbedea60a1672c06cce6305cebe42a0c',7),
    ('3a3507b6a','shape07/shape01','8c993864b5850176937077fa57409f9903070b4e8035419820cc104b41596a6a',3),
]


def need(ok,what):
    if not ok:
        raise ValueError(what)


def signed(version,path,pin):
    data=(HERE/path).read_bytes()
    need(hashlib.sha256(data).hexdigest()==pin and data==subprocess.check_output(
        ['git','show',version+':./'+path],cwd=HERE),path)
    return data.decode().splitlines()


def pages():
    out={}
    for v,f,h,n in LOGS:
        items=list(map(json.loads,signed(v,f+'.jsonl',h)))
        need(items[0]['event']=='START' and items[-1]['event']=='SUCCESS'
             and all(i['calls']==0 for i in items),'publication')
        refs=items[1]['sha'] if n==9 else {k:i['sha'] for k,i in items[-1]['pages'].items()}
        need(len(refs)==n and not set(refs)&set(out),'inventory')
        for k,pin in refs.items():
            body=signed(v,'report07/'+k,pin)
            need(len(body)<=500,'pages')
            out[k]=[(j,[s.strip() for s in line.split('|')[1:-1]])
                    for j,line in enumerate(body,1) if line.startswith('| ')]
    return out


def number(s):
    return F(s.replace('−','-').replace(',','.'))


def unit(n,nominal,amount,printed):
    weight=n*F(2000,2001)
    need(abs(weight-number(nominal))<=F(1,2000),'notional')
    if not n:
        need(printed=='—','missing')
        return
    # In percentage points, 1 bp per nominal contributes weight / (17*100).
    given=number(printed)
    need(abs(number(amount)*1700-weight*given)<=1700*F(1,20000)+weight*F(1,2000000),'unit interval')


def units(d):
    present=0
    for part in ('R','R1','R2'):
        name='MARGIN_'+part+'_1.md'
        old=d[name][1:]
        new=d['UNIT_'+part+'.md'][1:]
        need(len(old)==len(new)==193,'row count')
        for (i,x),(_,y) in zip(old,new):
            need(y[0]==f'[{i}]({name}#L{i})' and y[1:6]==x[:5] and x[8]==y[6],'source line')
            for side,n in enumerate(x[8].split('/')):
                for raw,corrected in [(16,7),(18,8)]:
                    unit(int(n),x[11].split('/')[side],x[raw].split('/')[side],
                         y[corrected].split('/')[side])
                present+=bool(int(n))
    # MARGIN is printed only on the entry axis, not the second (financial) axis.
    need(present==557,'nonempty entry sides')
    return present


def grid(returns,dates,bits):
    need(bits in (4,7) and len(dates)==len(returns)==7,'years')
    out=[]
    for mask in range(1<<bits):
        signs=[1-2*((mask>>(k if bits==7 else k//2))&1) for k in range(7)]
        out.append([min(F(sum(signs[i]*returns[i][j] for i in rng),sum(dates[i] for i in rng))
                        for rng in (range(4),range(4,7))) for j in range(3)])
    return out


def masks(d):
    rows=[r for _,r in d['MASKS.md']]
    annual=[r for r in rows if len(r)==5 and r[0].isdigit()]
    need([int(r[0]) for r in annual]==list(range(2015,2022)),'years')
    dates=[int(r[1]) for r in annual]
    need([sum(dates[:4]),sum(dates[4:])]==[1008,757],'trading days')
    returns=[list(map(int,r[2:])) for r in annual]
    counts={}
    for bits in (7,4):
        matrix=grid(returns,dates,bits)
        L=len(matrix)
        actual=[r for r in rows if len(r)==8 and r[0]==str(L)]
        need(len(actual)==L,'grid')
        for m,(r,line) in enumerate(zip(actual,matrix)):
            need(int(r[1])==m and r[2]==''.join('−' if m>>j&1 else '+' for j in range(bits)),'mask')
            need(all(abs(v/10**8-number(q))<=F(1,2*10**8)
                     for v,q in zip(line+[max(line)],r[3:7])),'statistic')
        for j,a in enumerate('ABC'):
            t=matrix[0][j]
            n=sum(s[j]>=t for s in matrix)
            nmax=sum(max(s)>=t for s in matrix)
            r,=[s for s in rows if len(s)==9 and s[:2]==[str(L),a]]
            need((n,nmax)==tuple(map(int,r[3:5])) and number(r[-1])==min(1,F(n*21082,L)),'counts')
            counts[L,a]=n
    return counts


def contrast(d):
    out={}
    for a,b in [('A','AJ'),('B','BY'),('C','Q')]:
        income=[s for _,s in d['INCOME.md'] if s[:2]==[a,b]]
        annual=[s for s in income if s[2].isdigit()]
        total,=[s for s in income if s[2]=='R']
        need(len(annual)==7 and sum(int(s[3]) for s in annual)==int(total[3]) and
             sum(int(s[4])-int(s[3]) for s in annual)==int(total[4]),'trades')
        for s in annual:
            need(abs(number(s[7])+number(s[8])-number(s[9]))<=F(15,10**7),'annual money')
        for k in range(3):
            need(abs(sum(number(s[7+k]) for s in annual)-number(total[15+k]))<=F(4,10**6),'years sum')
        rel=[s for _,s in d['EXCHANGE.md'] if len(s)==15 and s[:2]==[a,b]]
        need([s[2] for s in rel]==['R1','R2','R'],'parts')
        direct=[s for _,s in d['SHARED.md'] if s[0]==a and s[2]=='entire']
        need(len(direct)==3 and all(number(s[6])<0 for s in direct),'absolute day')
        for s in direct:
            need(abs(number(s[5])-number(s[6])-number(s[7]))<=F(15,10**6),'day and evening')
        out[a]=(sum(number(s[9])>0 for s in annual),sum(number(s[11])>0 for s in annual),
                [s[13] for s in rel],total[5:10])
    return out


if __name__=='__main__':
    docs=pages()
    print(len(docs),units(docs),masks(docs),contrast(docs))
