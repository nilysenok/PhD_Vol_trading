"""K534. Persistence of turnover displacement beyond contemporaneous amplitude."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import flow530 as flow, krug528_530 as day
from .krug513_515 import KEY,HS,VAL,K,ENDS,ROOT,warmup,source,run,forecast,boundary

SIGNALS = ['elapsed','exit_excess','dominance']
FEATURES = ['B','speed','transport']+SIGNALS


def preflight():
    paths = ['pool513','day528','flow530','duration531','clock532','mark533']
    subprocess.run([sys.executable,'-m','pytest','-q',
        *[f'tests/gl3v_gibrid/test_{p}.py' for p in paths]],check=True)


def spells(active):
    size = len(active)
    npairs,exits = np.zeros(size+1),np.zeros(size+1)
    elapsed = np.full(size,np.nan)
    excess = elapsed.copy()
    age = total = events = 0
    for i,flag in enumerate(active):
        if not np.isfinite(flag):
            age = 0
            continue
        if age:
            npairs[age] += 1
            total += 1
            if not flag:
                exits[age] += 1
                events += 1
        age = age+1 if flag else 0
        elapsed[i] = age/(1+age)
        p = (events+1)/(total+2)
        excess[i] = (exits[age]+22*p)/(npairs[age]+22)-p if age else 0.
    return elapsed,excess


def shifted_state(m):
    ref = m.shift().rolling(22).median()
    return m.gt(ref).astype(float).where(m.notna()&ref.notna())


def history(m):
    elapsed,exit_excess = spells(shifted_state(m).to_numpy())
    rows = m.rolling(22)
    mass = rows.sum()
    concentration = rows.max()/mass.where(mass>0,1.)
    return np.column_stack((elapsed,exit_excess,concentration))


@lru_cache(None)
def checked(end):
    x,z,inputs = flow.prepare(end)
    sha = pd.read_csv(ROOT/'deep_530/sources.csv')
    pd.testing.assert_frame_equal(pd.DataFrame(inputs),sha[sha.end.eq(end)].reset_index(drop=True))
    return x,z


@lru_cache(None)
def prepare(end):
    x,z = checked(end)
    x = x.copy()
    x[SIGNALS] = np.nan
    for t,b in x.groupby('ticker'):
        x.loc[b.index,SIGNALS] = history(b.transport)
    z = z.merge(x[KEY+SIGNALS],on=KEY,validate='many_to_one')
    return x,z,None


def baseline(q,h,stat,delta=0.,a=0.,b=0.,slope=0.,gamma=0.):
    x = q.speed.to_numpy()
    c = q.B.to_numpy()*stat*np.exp(delta*x)
    residual = q.transport.to_numpy()-b-slope*(x-a)
    return c,c*np.exp(gamma*np.nan_to_num(residual,nan=0.))


def base_fit(g,stat):
    x = g.speed.to_numpy()
    r = g.y.to_numpy()/(g.B.to_numpy()*stat)
    delta = flow.coefficient(x,r)
    amp = flow.estimate(x,r*np.exp(-delta*x),g.transport.to_numpy())
    return (stat,delta,*amp[:-1])


def estimate(w,m,r):
    ok = np.isfinite(w).all(1)&np.isfinite(m)
    if not ok.any():
        return np.zeros(w.shape[1]),0.,np.zeros(w.shape[1]),0.,0
    x,y = w[ok],m[ok]
    a,b = x.mean(0),y.mean()
    z = x-a
    slope = np.linalg.solve(np.einsum("ni,nj->ij",z,z)+22*np.eye(z.shape[1]),np.einsum("ni,n->i",z,y-b))
    u = y-b-np.einsum("ni,i->n",z,slope)
    return a,b,slope,flow.coefficient(u,r[ok]),len(x)


def predict(w,m,pars):
    a,b,slope,gamma,n = pars
    z = m-b-np.einsum("ni,i->n",w-a,slope)
    ok = np.isfinite(z)
    shift = np.where(ok,gamma*z,0.)
    return shift,dict(n=n,gamma=gamma,available=int(ok.sum()),changed=int((abs(shift)>1.e-12).sum()))


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    for (h,t),g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        p = base_fit(g,model[h].loc[t,22])
        r = g.y.to_numpy()/baseline(g,h,*p)[1]
        w = g[['speed','transport']].to_numpy()
        result[h,t] = p,[estimate(w,g[m].to_numpy(),r) for m in SIGNALS]
    return model,result


def adjust(q,h,model):
    stat,params = model
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        w = g[['speed','transport']].to_numpy()
        if (h,t) in params:
            p,par = params[h,t]
        else:
            p,par = (stat[h].loc[t,22],),[estimate(w[:0],w[:0,0],w[:0,0])]*3
        c,d = baseline(g,h,*p)
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        for k,m,theta in zip(K,SIGNALS,par):
            shift,info = predict(w,g[m].to_numpy(),theta)
            v.loc[g.index,k] = d*np.exp(shift)
            v.loc[g.index,f'd{k}'] = d
            details.append(dict(h=h,ticker=t,k=k,**info))
    return v,details


def engine(n):
    if n==587:
        from . import clock587
        return clock587
    if n==586:
        from . import range586
        return range586
    if n==585:
        from . import krug585_587
        return krug585_587
    if n==584:
        from . import delayed584
        return delayed584
    if n==583:
        from . import origin583
        return origin583
    if n==582:
        from . import krug582_584
        return krug582_584
    if n==581:
        from . import joint581
        return joint581
    if n==580:
        from . import share580
        return share580
    if n==579:
        from . import krug579_581
        return krug579_581
    if n==578:
        from . import phase578
        return phase578
    if n==577:
        from . import load577
        return load577
    if n==576:
        from . import krug576_578
        return krug576_578
    if n==575:
        from . import triad575
        return triad575
    if n==574:
        from . import tail574
        return tail574
    if n==573:
        from . import krug573_575
        return krug573_575
    if n==572:
        from . import pause572
        return pause572
    if n==571:
        from . import wait571
        return wait571
    if n==570:
        from . import krug570_572
        return krug570_572
    if n==569:
        from . import spread569
        return spread569
    if n==568:
        from . import reentry568
        return reentry568
    if n==567:
        from . import krug567_569
        return krug567_569
    if n==566:
        from . import episodes566
        return episodes566
    if n==565:
        from . import turnover565
        return turnover565
    if n==564:
        from . import krug564_566
        return krug564_566
    if n==563:
        from . import parts563
        return parts563
    if n==562:
        from . import transfer562
        return transfer562
    if n==561:
        from . import krug561_563
        return krug561_563
    if n==560:
        from . import size560
        return size560
    if n==559:
        from . import chance559
        return chance559
    if n==558:
        from . import krug558_560
        return krug558_560
    if n==557:
        from . import rebalance557
        return rebalance557
    if n==556:
        from . import response556
        return response556
    if n==555:
        from . import krug555_557
        return krug555_557
    if n==554:
        from . import risk554
        return risk554
    if n==553:
        from . import grid553
        return grid553
    if n==552:
        from . import krug552_554
        return krug552_554
    if n==551:
        from . import timing551
        return timing551
    if n==550:
        from . import assign550
        return assign550
    if n==549:
        from . import krug549_551
        return krug549_551
    if n==548:
        from . import cov548
        return cov548
    if n==547:
        from . import shift547
        return shift547
    if n==546:
        from . import krug546_548
        return krug546_548
    if n==545:
        from . import mix545
        return mix545
    if n==544:
        from . import shrink544
        return shrink544
    if n==543:
        from . import krug543_545
        return krug543_545
    if n==542:
        from . import obs542
        return obs542
    if n==541:
        from . import edge541
        return edge541
    if n==540:
        from . import krug540_542
        return krug540_542
    if n==539:
        from . import phase539
        return phase539
    if n==538:
        from . import depth538
        return depth538
    if n==537:
        from . import krug537_539
        return krug537_539
    if n==536:
        from . import mass536
        return mass536
    if n==535:
        from . import pairs535
        return pairs535
    if n==534:
        from . import krug534_536
        return krug534_536
    if n==533:
        from . import mark533
        return mark533
    if n==532:
        from . import clock532
        return clock532
    if n!=531:
        raise ValueError(n)
    return sys.modules[__name__]


@lru_cache(maxsize=48)
def train(n,period,b):
    e = engine(n)
    return e.fit(e.prepare(ENDS[period]),boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    e = engine(n)
    x = e.prepare(ENDS[period])[0]
    q = p[KEY].merge(x[KEY+e.FEATURES],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = e.adjust(g,h,train(n,period,b))[0][list(K)]
    if not (np.isfinite(v[q.B.notna()])&v[q.B.notna()].gt(0)).all(axis=None):
        raise ValueError('invalid forecast')
    return forecast(p,v,n)


def execute(n,check):
    for name in ('validation.csv','diagnostics.csv','decomposition.csv','DECISION.md',*getattr(engine(n),'EXTRA',())):
        path = ROOT/f'early_{n}'/name
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
            raise ValueError('early validation')
    note = 'выбор памяти RV' if n>=549 else 'время участия и риск'
    if n==587:
        note = 'цены при достижении границ долей объёма'
    if n==586:
        note = 'цена у края диапазона и продолжение при изменении участия'
    if n==585:
        note = 'возвраты к посещённым ценам закрытия и объём при возврате'
    if n==584:
        note = 'масштаб и время выигрыша быстрой памяти на зрелых целях'
    if n==583:
        note = 'природа сдвига между двумя непересекающимися частями истории'
    if n==582:
        note = 'масштаб и доли 17 синтетических утренних запросов'
    if n==581:
        note = 'совместное обучение отклика 51 задачи в QLIKE'
    if n==580:
        note = 'масштаб и состав риска на общей дате запроса'
    if n==579:
        note = 'синхронность личных и чужих рангов амплитуд'
    if n==578:
        note = 'время совпадения и обновление цен облигаций'
    if n==577:
        note = 'индивидуальная экспозиция и эффект общей даты'
    if n==576:
        note = 'прямая связь и эффект обратной шкалы'
    if n==575:
        note = 'направление и время трёх внешних движений'
    if n==574:
        note = 'превышение и условный остаток при пороге среза'
    if n==573:
        note = 'форма месячного пути на шкале дисперсии'
    if n==572:
        note = 'цензура последнего движения и реакция классов риска'
    if n==571:
        note = 'продолжительность наблюдаемого выхода цены из полосы'
    if n==570:
        note = 'штраф на функцию и передача очищенного отклика'
    if n==569:
        note = 'группы по прошлому сходству и локальное участие'
    if n==568:
        note = 'продолжение, первый выход и условный масштаб'
    if n==567:
        note = 'влияние квартала, переносимость и прямой отклик QLIKE'
    if n==566:
        note = 'продолжение, повторный вход и затухание'
    if n==565:
        note = 'сопоставимый оборот при равной энергии'
    if n==564:
        note = 'направление передачи внутри сессии'
    if n==563:
        note = 'согласованность моментов и разложение хвоста'
    if n==562:
        note = 'перенос между бумагами и асимметрия частей дня'
    if n==561:
        note = 'измерение и сохранение движения по свечам'
    if n==560:
        note = 'масштаб положительного избытка RV над BV'
    if n==559:
        note = 'прямая вероятность избытка RV над BV'
    if n==558:
        note = 'фильтр фоновой дисперсии'
    if n==557:
        note = 'гражданский календарь и дрейф весов'
    if n==556:
        note = 'устойчивость порядка и перенос отклика'
    if n==555:
        note = 'парный порядок RVI и бумаги'
    if n==554:
        note = 'порядок переоценки RVI и бумаги'
    run(n,check,[f'P{k}' for k in K],calculate,note+', после full и 2019')


if __name__=='__main__':
    preflight()
    day.early(531,engine(531),'--check' in sys.argv)
