"""Independent K836 weighted diagnostics; no transferred issue or loss."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.screen591 import source

BASE=Path(__file__).resolve().parents[1]


def profile(w,r,q,d):
    W=float(np.sum(w));A=float(np.sum(w*q));B=float(np.sum(w*r))
    ordinary=float(np.sum(w*((q-np.log(q)-1)-(r-np.log(r)-1))))
    qn=q/(A/W);rn=r/(B/W)
    relative=float(np.sum(w*((qn-np.log(qn)-1)-(rn-np.log(rn)-1))))
    scale=float(A-B-W*np.log(A/B))
    np.testing.assert_allclose(ordinary,relative+scale,atol=1e-11)
    np.testing.assert_allclose(relative,W*np.log(A/B)+np.sum(w*d),atol=1e-11)
    return dict(W=W,n=len(w),ordinary=ordinary,profile=relative,scale=scale)


def contrast(w,b,rc,rj):
    out={};W=float(np.sum(w))
    for key,rho in [('C',rc),('LJ',rj)]:
        g=float(np.sum(w*b*(1-rho)));hh=w*rho*b*b
        out.update({f'g_{key}':g,f'gain_slope_{key}':-g,f'Hlo_{key}':float(np.sum(hh*np.exp(-np.maximum(b,0)))),f'H0_{key}':float(np.sum(hh)),f'Hhi_{key}':float(np.sum(hh*np.exp(np.maximum(-b,0))))})
    delta=rc-rj;mb=float(np.average(b,weights=w));md=float(np.average(delta,weights=w))
    covariance=float(np.average(b*delta,weights=w)-mb*md)
    gap=float(np.sum(w*b*delta));tau=1e-12*max(1.,float(np.sum(w*abs(b)*(1+rj))))
    np.testing.assert_allclose(gap,out['g_LJ']-out['g_C'],atol=1e-11)
    np.testing.assert_allclose(gap,W*(covariance+mb*md),atol=1e-11)
    status='nonimproving_positive_ray' if out['g_LJ']>tau else ('negative_derivative_only' if out['g_LJ']< -tau else 'numeric_uncertain')
    out.update(W=W,n=len(w),mean_b=mb,mean_delta_rho=md,covariance=covariance,covariance_contribution=W*covariance,mean_contribution=W*mb*md,gap=gap,tau=tau,status=status)
    return out


def labels(frame,s,names,h,end):
    y=np.full((len(s),17),np.nan);v=np.full(y.shape,np.datetime64('NaT'),dtype='datetime64[D]')
    for j,name in enumerate(names):
        own=frame[(frame.ticker==name)&(frame.date<=end)].sort_values('date')
        dates=own.date.to_numpy(dtype='datetime64[D]');rv=own.rv.to_numpy()
        loc=np.searchsorted(dates,s);valid=(loc+h<len(dates))&(dates[np.minimum(loc,len(dates)-1)]==s)
        y[valid,j]=rv[loc[valid]+h];v[valid,j]=dates[loc[valid]+h]
    return y,v


def main():
    synthetic()
    panels={tag:source(f'{yr}-12-31') for tag,yr in [('full',2016),('T2019',2018)]}
    ledger=pd.read_csv(BASE/'deep_831/ledger.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).loss
    tables={k:[] for k in ('profile_days','profile_totals','derivative_days','derivative_totals','exactchecks')}
    for path in sorted((BASE/'early_831').glob('*.npz')):
        tag,block,h=path.stem.split('_');h=int(h);key=dict(branch=tag,block=block,h=h)
        with np.load(path) as a,np.load(BASE/'early_828'/f'evaluate_{tag}_{block}_{h}.npz') as old:
            for left,right in [('query_s','s'),('query_B','B'),('query_LJ','L_J'),('names','names')]:np.testing.assert_array_equal(a[left],old[right])
            end=pd.Period(block,freq='Q' if 'Q' in block else 'Y').end_time
            y,v=labels(panels[tag],old['s'],old['names'],h,end);np.testing.assert_array_equal(y,old['y'])
            good=y>0;weights=np.broadcast_to(1/(17*good.sum(axis=0)),y.shape)[good]
            rc=y[good]/a['forecasts'][0][good];rj=y[good]/a['query_LJ'][good]
            b=np.log(a['forecasts'][1][good]/a['forecasts'][0][good])
            source_delta=float(np.sum(weights*(rc*np.expm1(-b)+b)))
            expected=float(ledger.loc[tag,block,h,'F']-ledger.loc[tag,block,h,'C'])
            np.testing.assert_allclose(source_delta,expected,atol=1e-11)
            tables['exactchecks'].append(dict(**key,source_delta=source_delta,known_delta=expected,error=source_delta-expected))
            clocks={'s':np.broadcast_to(old['s'][:,None],y.shape)[good],'v':v[good]}
            for clock,dates in clocks.items():
                groups=[(str(day),dates==day) for day in np.unique(dates)]
                derivative=[]
                for day,take in groups:
                    row=dict(**key,grouping=clock,date=day,**contrast(weights[take],b[take],rc[take],rj[take]))
                    derivative.append(row);tables['derivative_days'].append(row)
                total=contrast(weights,b,rc,rj)
                greatest=max(derivative,key=lambda row:abs(row['g_LJ']))
                total.update(largest_abs_date=greatest['date'],largest_abs_g=greatest['g_LJ'],g_without_largest_abs=total['g_LJ']-greatest['g_LJ'])
                tables['derivative_totals'].append(dict(**key,grouping=clock,**total))
                for rule,f in zip('CFSM',a['forecasts']):
                    q=y[good]/f[good];d=np.log(f[good]/a['query_LJ'][good]);local=[]
                    for day,take in groups:
                        row=dict(**key,grouping=clock,rule=rule,date=day,**profile(weights[take],rj[take],q[take],d[take]))
                        tables['profile_days'].append(row);local.append(row)
                    summed={field:sum(row[field] for row in local) for field in ('ordinary','profile','scale')}
                    np.testing.assert_allclose(summed['ordinary'],ledger.loc[tag,block,h,rule]-ledger.loc[tag,block,h,'L_J'],atol=1e-11)
                    tables['profile_totals'].append(dict(**key,grouping=clock,rule=rule,**summed))
        print(path.name,flush=True)
    report={}
    for name,rows in tables.items():
        own=pd.DataFrame(rows);ref=pd.read_csv(BASE/f'deep_833/{name}.csv',dtype={'block':str})
        keys=[k for k in ('branch','block','h','grouping','rule','date') if k in own]
        own=own.sort_values(keys).reset_index(drop=True);ref=ref.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[ref.columns],ref,atol=1e-11,rtol=1e-11,check_dtype=False)
        report[name]=len(own)
    report['passed']=True
    Path(__file__).with_name('validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def synthetic():
    w=np.array([.03,.12,.1,.25]);r=np.array([.4,1.3,2.,.8]);b=np.array([-.2,.3,.1,-.4])
    fields=contrast(w,b,r,r)
    def loss(alpha):return float(np.sum(w*(r*np.expm1(-alpha*b)+alpha*b)))
    eps=1e-4
    np.testing.assert_allclose((loss(eps)-loss(-eps))/(2*eps),fields['g_C'],atol=1e-9)
    np.testing.assert_allclose((loss(eps)+loss(-eps))/(eps*eps),fields['H0_C'],atol=1e-8)
    for alpha in np.linspace(0,1,11):
        h=float(np.sum(w*r*b*b*np.exp(-alpha*b)))
        assert fields['Hlo_C']<=h+1e-12 and h<=fields['Hhi_C']+1e-12
    same=profile(w,r,r,np.zeros(4));assert abs(same['ordinary'])<1e-12
    common=profile(w,r,r*np.exp(-.4),np.full(4,.4));assert abs(common['profile'])<1e-12
    profile(w,r,r*np.exp(-b),b)
    contrast(w,b,r,r*np.array([1.2,.9,1.4,.5]))
    print('independent833 synthetic PASS')


if __name__=='__main__':main()
