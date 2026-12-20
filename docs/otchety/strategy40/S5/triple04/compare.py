"""Reproduce the numeric tables of TRIPLE04 using only the seven-text receipt."""
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction as Q
import sys
from .economy import as_bounds,printed,per_order,normalize,separate,threshold
from .receive import HERE,NAMES,journal,require,digest
SHA='5ded639ff97bf61a1fabcc4828a32a2a6190d86cea1f7d0e2f1c372fadd7c77c'
GRANT='6456b912642bd80f36779aa476d753fa2bd005e8d735ee97e331219538c45ae6'
WEIGHT=Q.from_float(2000/2001)
PARTS=('R','R1','R2')
LETTERS='ABC'


def number(val):
    return int(val.replace(' ',''))


def f(x,n=4):
    if x is None:
        return '—'
    v=as_bounds(x).mid()
    return f'{Decimal(v.numerator)/Decimal(v.denominator):.{n}f}'.replace('-','−').replace('.',',')


class Review:
    def __init__(self):
        a,b=journal(HERE/'joint01.jsonl',SHA)
        from peer606.record import packed
        require(digest(packed({k:a[k] for k in ('pins','method','scope')}))==GRANT,'grant')
        self.rows=[{i:[x.strip() for x in line.strip().strip('|').split('|')]
                    for i,line in b[k]['rows']} for k in NAMES]
        self.checked=0
        self.signs=defaultdict(list)
        self.tables=[]

    def equal(self,a,b,label):
        self.checked+=1
        require(as_bounds(a).overlaps(b),label)

    def verify_sign(self,x,label):
        require(x.sign() is not None,'rounding '+label)
        self.signs[label].append(x.sign())

    def row(self,doc,i,*name):
        row=self.rows[doc][i]
        require(tuple(row[:len(name)])==name,(doc,i,name))
        return row[len(name):]

    def values(self,doc,i,*name):
        return [printed(t) for t in self.row(doc,i,*name)]

    def table(self,fields,rows):
        def line(cells):
            require(len(fields)==len(cells),'table width')
            return '| '+' | '.join(str(x) for x in cells)+' |'
        self.tables.append('\n'.join([line(fields),line(['---']*len(fields)),*map(line,rows)]))

    def accounts(self):
        self.six={}
        for i,k in enumerate(['REF']+[p+c for p in ('05 ','06 ','06 E_') for c in LETTERS]):
            for j,p in enumerate(PARTS):
                t=self.row(6,226+3*i+j,k,p)
                n=number(t[0])
                z,g,fee,net,rf,x,k5=map(printed,t[1:])
                self.equal(g-fee,net,'charge')
                self.equal(net-rf,x,'capital')
                self.six[k,p]=(n,z,g,fee,net,rf,x,k5)
                if j==0:
                    full=self.row(6,147+i,k)
                    require(number(full[0])==n,'buys')
                    self.equal(printed(full[2]),Q(1000*n,30005),'frequency')
                    self.equal(fee,Q(5*(n+number(full[1])),1700),'turn')
                    vals=self.values(6,163+i,k)
                    for v,y in zip((g,fee,net,rf,x,fee+rf),vals):
                        self.equal(per_order(v,n,1),y,'bp')
                    self.equal(self.values(6,179+i,k)[5],k5,'rank')
                    if k=='REF' or k.startswith('05'):
                        old=self.row(4,82 if not i else 83+i,k.split()[-1])
                        require(n==number(old[0]),'05 n')
                        for v,y in zip((fee,net,rf,x,k5),old[1:]):
                            self.equal(v,printed(y),'05 independent')
            for pos in (0,2,3,4,5,6):
                self.equal(self.six[k,'R'][pos],sum(self.six[k,p][pos] for p in PARTS[1:]),'sum')
            if k=='REF' or k.startswith('06 E'):
                require(self.row(5,140 if not i else 134+i,k.split()[-1])==
                        self.row(6,179+i,k)[:4],'goals')
        for i in range(36):
            day=self.row(1,11+i)
            require(self.row(1,47+i)==['E_'+day[0],*day[1:]],'same clock')
            self.equal(printed(day[10])-printed(day[11]),printed(day[12]),'day net')
            self.equal(printed(day[4])+printed(day[5]),printed(day[6]),'pre-entry')
        for i in (153,157,161):
            for j in (0,2):
                require(self.row(1,i+j)[1:]==self.row(1,164+j//2)[1:],'evening slots')

    def complete(self):
        totals,units=[],[]
        for s in ('С6‑05','С5‑06','С6‑06'):
            for i,c in enumerate(LETTERS):
                label=s+' '+c
                if s=='С5‑06':
                    token='E_'+c
                    g,t,net,x,k=self.values(0,198+i,token)
                    count,change,z,v,y,k0,scaled=self.row(3,119+i,'06/'+c)
                    n=number(count)
                    self.equal(g-t,net,label)
                    for var,other in zip((net,x,k),(v,y,k0)):
                        self.equal(var,printed(other),label)
                    self.verify_sign(printed(scaled),'net_equal_R')
                    obs=self.row(1,(25,37,46)[i],c,'R')
                    require(number(obs[0])==n and number(obs[6])==n,'05 count')
                    gross,fee,y=map(printed,obs[-3:])
                    for v,w in zip((g,t,net),(gross,fee,y)):
                        self.equal(per_order(v,n,WEIGHT),w,label)
                    paid=-t
                    need=fee
                    extra=-per_order(x,n,WEIGHT)
                    shift=n
                else:
                    old=s=='С6‑05'
                    j=i if old else i+3
                    token=('05 ' if old else '06 E_')+c
                    g,paid,net,capital,x,k=self.values(6,16+j,token)
                    self.equal(g+paid,net,label)
                    self.equal(net+capital,x,label)
                    ref=self.six['REF','R']
                    book=self.six[token,'R']
                    shift=book[0]-ref[0]
                    for pos,v in enumerate((g,-paid,net,-capital,x,k),2):
                        self.equal(book[pos]-ref[pos],v,label)
                    if old:
                        n=book[0]
                        gross,fee,*_=self.values(6,164+i,token)
                        need=gross-per_order(net,n,1)
                        extra=-per_order(x,n,1)
                    else:
                        n=number(self.row(6,55+3*i,'E_'+c,'R')[0])
                        gross,fee,_=self.values(6,55+3*i,'E_'+c,'R')[1:4]
                        limits=self.values(6,100+i,'E_'+c)
                        need=limits[-2]
                        extra=self.values(5,104+3*i,'E_'+c,'R')[-1]
                        self.equal(gross+extra,limits[-1],'X hurdle')
                        self.equal(extra,-per_order(x,n,1),'X mismatch')
                        self.equal(need,gross-per_order(net,n,1),'net mismatch')
                        self.equal(self.values(5,104+3*i,'E_'+c,'R')[-2],need-gross,'net gap')
                for num in (net,x,k):
                    self.verify_sign(num,'complete')
                totals.append((label,str(shift).replace('-','−'),f(g),f(paid),f(net),f(x),f(k)))
                deficit,_=threshold(gross,fee)
                units.append((label,n,f(Q(n,7),1),f(gross,3 if s=='С5‑06' else 4),f(fee,3 if s=='С5‑06' else 4),f(deficit,3),
                              f(need,2),f(extra,2)))
        self.table(['К своему вечеру','Δпокупки','Δвал','Экономия комиссии','Δnet','ΔX','ΔK5'],totals)
        self.table(['Покупки','n','n в год','Вал','Комиссия','Комиссия − вал',
                    'Вал для равенства net','Не хватает до X вечера'],units)

    def scaled(self):
        totals=[]
        for j,k in enumerate([p+c for p in ('05 ','06 E_') for c in LETTERS]):
            raw=self.values(6,26+j,k)
            out=[]
            for h,p in enumerate(PARTS):
                u=self.six[k,p]
                v=self.six['REF',p]
                if h:
                    for m,amount in zip((4,6,7),raw[3*h-3:3*h]):
                        self.equal(u[m]-v[m],amount,'parts')
                for pos in (4,6):
                    scaled=normalize(u[pos],v[pos],u[1],v[1])
                    self.verify_sign(scaled,'net_equal_'+p if pos==4 else 'X_equal_'+p)
                    out.append(f(scaled,3))
            totals.append(('С6‑'+k,*out))
        self.table(['Равная загрузка','Δnet','ΔX','Δnet₁','ΔX₁','Δnet₂','ΔX₂'],totals)

    def controls(self):
        totals=[]
        for s,left,right in [('С6‑05','05 ',('AF','BF','CG')),
                              ('С5‑06','',('TA','BY','TC')),
                              ('С6‑06','06 ',('AD','BZ','CU'))]:
            for i,c in enumerate(LETTERS):
                label=s+' '+c+'/'+right[i]
                if not left:
                    _,g,paid,net,x,k=self.values(0,157+i,c+'−'+right[i])
                    own=self.row(3,44+i,'06/'+c+'−'+right[i])
                    self.equal(printed(own[2])+printed(own[3]),net,label)
                    self.equal(printed(own[4]),paid,label)
                    scaled=printed(own[-1])
                    ratios=['—']*3
                else:
                    j=i+(0 if left=='05 ' else 3)
                    g,paid,net,capital,x,k=self.values(6,114+j,left+c+'/'+right[i])
                    self.equal(net+capital,x,label)
                    base=self.values(6,130+j,left+right[i])
                    ratios=[]
                    for h,p in enumerate(PARTS):
                        v=self.six[left+c,p]
                        if not h:
                            self.equal(v[6]-base[1],x,label)
                        y=normalize(v[6],base[h*2+1],v[1],base[h*2])
                        self.verify_sign(y,'control_'+p)
                        ratios.append(f(y,3))
                    scaled=None
                self.equal(g+paid,net,label)
                self.verify_sign(g,'gross')
                self.verify_sign(net,'controls')
                totals.append((label,f(g),f(paid),f(net),f(x),f(scaled),*ratios))
        self.table(['К близкому правилу','Δвал','Экономия комиссии','Δnet','ΔX',
                    'Равн. net','Равн. X','Равн. X₁','Равн. X₂'],totals)

    def substitutions(self):
        swaps,rest,risks=[],[],[]
        for i,c in enumerate(LETTERS):
            shared,kept,entered,new,bp1,missed,old,bp2,delta=self.row(6,40+i,c)
            n=self.six['05 '+c,'R'][0]
            require(number(shared)+number(entered)==n and number(shared)+number(missed)==844,'05 keys')
            self.equal(printed(new)-printed(old),printed(delta),'05 Δnet')
            self.equal(printed(kept)+printed(new),self.six['05 '+c,'R'][4],'05 net')
            self.equal(printed(kept)+printed(old),self.six['REF','R'][4],'05 REF')
            for pp,cnt,unit in [(new,entered,bp1),(old,missed,bp2)]:
                self.equal(per_order(printed(pp),number(cnt),1),printed(unit),'05 conditional')
            swaps.append((c,shared,entered,new,bp1,missed,old,bp2))
            code='E_'+c
            for j,p in enumerate(PARTS):
                day=self.row(6,55+3*i+j,code,p)
                evening=self.row(6,70+3*i+j,code,p)
                peer=self.row(5,102+3*i+(j-1)%3,code,p)
                n=number(day[0])
                total=printed(peer[3])
                direct=printed(evening[2])
                night,indirect=separate(total,printed(day[4]),printed(day[5]),direct)
                self.equal(printed(peer[0]),printed(day[4]),'day')
                self.equal(printed(peer[1]),night,'night')
                self.equal(printed(day[6])+printed(day[7]),printed(day[8]),'day X')
                self.equal(printed(peer[4]),printed(day[8]),'X')
                k,l,m,b=(number(evening[idx]) for idx in (0,1,3,5))
                require(k+l+m==self.six['REF',p][0] and
                        k+b+n==self.six['06 '+code,p][0],'composition')
                if j:
                    continue
                self.equal(indirect,printed(evening[4])+printed(evening[6]),'cascade')
                direct_n,am,pm,diff,others,value,unit,chain,net=self.row(6,87+i,code)
                require(number(direct_n)==l and n==l+number(others),'direct')
                self.equal(-direct,printed(pm),'same night')
                self.equal(printed(am)-printed(pm),printed(diff),'swap')
                self.equal(printed(diff)+printed(value)+printed(chain),printed(net),'net')
                self.equal(printed(net),total,'06')
                self.equal(printed(chain),indirect,'06 chain')
                self.equal(per_order(printed(value),number(others),1),printed(unit),'06 other')
                rest.append((code,l,am,pm,diff,others,value,unit,chain,net))
            for line in (209+i,212+i,215+i):
                label=self.rows[6][line][0]
                m=self.row(6,line,label)
                both,loss,risk,common=map(number,m[1:5])
                require(0<=common<=risk<=both and 0<=loss-common<=both-risk,'dates')
                if line in range(212,215):
                    require(risk==0 and m[5]=='—','disjoint')
                risks.append((label,both,risk,loss,common,both-risk,loss-common))
            for j in (0,3):
                x=self.values(6,195+i+j,('05 ' if not j else '06 E_')+c)
                self.equal(sum(x[-4:]),self.values(6,16+i+j,('05 ' if not j else '06 E_')+c)[-1],
                           '05/06 K5')
        self.table(['С6‑05','Общие','Новые','net новых','б.п.','Убрано','net убранных','б.п.'],swaps)
        self.table(['С6‑06','Замен','День','Вечер','Δзамен','Остальные','Их net','б.п.','Цепь','Δnet'],rest)
        self.table(['С6','Общие даты','С общим временем','Обе в минусе','Из них с общим временем',
                    'Без общего времени','Из них обе в минусе'],risks)

    def secondary(self):
        rows=[]
        for i,c in enumerate(LETTERS):
            for j,name in enumerate(('05 '+c,'06 E_'+c)):
                base='05 ALL' if not j else '06 E_'+('AD','BZ','CU')[i]
                key=name+'/'+base[3:]
                g,paid,net,capital,x,k=self.values(6,(111,120)[j]+i,key)
                self.equal(g+paid,net,'alternate net')
                self.equal(net+capital,x,'alternate X')
                ref=self.values(6,129 if not j else 136+i,base)
                ratios=[]
                for h,p in enumerate(PARTS):
                    u=self.six[name,p]
                    val=normalize(u[6],ref[2*h+1],u[1],ref[2*h])
                    self.verify_sign(val,'alt_'+p)
                    if not h:
                        self.equal(u[6]-ref[1],x,'alternate base')
                    ratios.append(f(val,3))
                rows.append((key,f(g),f(paid),f(net),f(capital),f(x),*ratios))
        self.table(['С6','Δвал','Экономия комиссии','Δnet','Экономия на загрузке',
                    'ΔX','Равн. X','Равн. X₁','Равн. X₂'],rows)

    def verify(self):
        self.accounts()
        self.complete()
        self.scaled()
        self.controls()
        self.secondary()
        self.substitutions()
        return '\n\n'.join(self.tables)


if __name__=='__main__':
    _,action=sys.argv
    review=Review()
    report=review.verify()
    if action=='tables':
        print(report)
    elif action=='verify':
        doc=(HERE.parent/'TRIPLE04.md').read_text(encoding='utf-8')
        require([line for line in report.splitlines() if line.startswith('|')]==
                [line for line in doc.splitlines() if line.lstrip().startswith('|')],'printed tables')
        for path in NAMES:
            relative='../'+path if path.startswith('S6/') else path[3:]
            require(']('+relative+')' in doc,relative)
        require(SHA in doc and GRANT in doc,'pins')
    else:
        raise ValueError('tables or verify')
    print('PASS',review.checked,len(review.tables),sum(table.count('\n')-1 for table in review.tables))
    print({k:(x.count(1),len(x)) for k,x in review.signs.items()})
