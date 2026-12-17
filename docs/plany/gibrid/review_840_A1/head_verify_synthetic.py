"""Own head replay/certificate/issue algebra on invented FULL/C_ONLY/COLD only."""
from pathlib import Path
import json,sys
import numpy as np
from . import head_verify_math as own
from .process_compare import same,features
from models_v2.gl3v.gibrid import a1_fit_math840 as primary

DOC=Path(__file__).resolve().parent


def main():
    solved=0;worst=0.;gradient=0.
    for m,policy in ((9,'FULL'),(17,'FULL'),(9,'C_ONLY'),(8,'COLD_LJ')):
        i=np.repeat(np.arange(m),24);t=np.tile(np.arange(24),m)+i
        x=np.column_stack((np.sin(t*.21+i*.17),np.cos(t*.31-i*.11),np.sin(t*.53+i*.33)))
        if policy=='C_ONLY':x[:,2]=2*x[:,1]
        ds=np.datetime64('2015-01-01')+t.astype('timedelta64[D]')
        civil=np.arange(np.datetime64('2015-04-01'),np.datetime64('2015-04-07'))
        z=np.arange(6)[:,None]+np.arange(17)[None,:]/3
        mu=np.exp(np.stack((.05*np.sin(z),.05*np.sin(z)+.03*np.cos(z),
                           .05*np.sin(z)+.03*np.cos(z)+.02*np.sin(z/2)),axis=2))
        reasons=np.zeros((6,17),int);reasons[0,0]=3;mu[0,0]=np.nan
        at=np.array([0,2,4]);civil_lj=np.exp(.1*np.cos(z));lj=civil_lj[at]
        ready=reasons[at]==0
        arrays=dict(train_i=i,train_s=ds,train_x=x,train_v=ds[:,None]+np.array([1,5,22]).astype('timedelta64[D]'),
            cut=np.datetime64('2015-04-01'),active=np.arange(m),
            rank=np.array([0,0] if m<9 else [1,0] if policy=='C_ONLY' else [1,1]),
            head_policy=np.array(policy),s=civil[at],query_LJ=lj,query_x=features(mu[at],lj,ready),
            query_ready=ready,civil_s=civil,civil_mu=mu,civil_reason=reasons)
        choice,specs,take=primary.prepare(arrays)
        ratio=np.exp(.1*x[take,0]+.03*x[take,1]+.02*x[take,2])
        certs,params=primary.fit(choice,specs,ratio);output=primary.issue(arrays,choice,params,civil_lj)
        output.update(certs,fit_take=take)
        a,p,n,error,g=own.fit_and_check(arrays,output,ratio)
        assert a==choice;solved+=n;worst=max(worst,error);gradient=max(gradient,g)
        cx=features(mu,civil_lj,reasons==0)
        issued,eta=own.issue(choice,p,civil_lj,cx,reasons==0)
        same(output['civil_forecasts'],issued,strict=True);same(output['civil_eta'],eta)
        same(output['forecasts'],issued[:,at],strict=True)
        counts,passed=own.support(arrays,issued[:,at]);pc,pp=primary.support(arrays,output)
        same(counts,pc);assert passed==pp
        if policy=='C_ONLY':
            for k in (1,2,3):np.testing.assert_array_equal(issued[0],issued[k])
    result=dict(passed=True,scope='PURE_INDEPENDENT_A1_HEAD_REPLAY',historical_reads=0,
        actual_head_fit=0,quality=0,own_root_mp55=True,Decimal40_certificates=True,
        synthetic_solvers=solved,max_beta_error=worst,max_true_gradient=gradient,
        policies=['FULL9','FULL17','C_ONLY','COLD_LJ'],civil_native_projection=True,
        common_only_unknown_cap=True,support_formula=True)
    path=DOC/'head_preparation.json'
    if '--check' in sys.argv:
        old=json.loads(path.read_text())
        for k in ('max_beta_error','max_true_gradient'):old.pop(k);result.pop(k)
        assert old==result
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS own HEAD replay pure FULL9/FULL17/C_ONLY/COLD, mp55/Decimal/cap/civilprojection/support')


if __name__=='__main__':main()
