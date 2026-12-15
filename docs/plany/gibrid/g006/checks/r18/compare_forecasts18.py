"""All exported author rows versus prior frozen independent R18, no author code."""
from fractions import Fraction as Q
import hashlib,json
from compare_tools18 import *
from compare_forecast_math18 import prove,bits
from read_own18 import load,queries,models
from timeline import blocks
from composition import NAMES
from serialize18 import seal,flatten
from storage18 import checksum


def coeffs():
    author=csvrows('coefficients');own=load(HERE/'COEFFICIENTS_INITIAL.jsonl.gz')
    index={(r['branch'],r['block'],22,r['ticker']):r for r in author}
    equal(len(index),306,'coefficients','unique_keys');count('coefficient_rows',len(own))
    for o in own:
        key=o['branch'],o['block'],22,o['ticker'];a=index[key]
        for x,y in [('N','n'),('n_dates','n_dates'),('n_zero_Y','n_zero_Y')]:equal(o[x],int(a[y]),key,y)
        for f in ('cut','last_s','last_tp','train_keys_sha256'):equal(o[f],a[f],key,f)
        equal(o['ready'],flag(a['ready']),key,'ready')
        for field in ('rank0','rankR','rankJ','rankOLS'):equal(o[field],int(a[field])if a[field]else None,key,field)
        for field in [k[:-4]for k in a if k.endswith('_num')]:
            truth=rational(a,field);expected=Q(o[field+'_num'],o[field+'_den'])if o[field+'_num']is not None else None
            if expected is None:equal(truth,None,key,field+'_NA')
            else:
                near(expected,truth,key,field,strict=True)
                cert=certificate(a,field,key)
                if cert is None or not cert[0]<=truth<=cert[1]:problem(key,field,'own_exact_rational_not_enclosed',truth,cert)
            if expected is None and a[field+'_status']!='NA':problem(key,field,'cold_status_NA',None,a[field+'_status'])
        for field in ('normal_beta0_error','normal_betaR_error','normal_betaJ_error','normal_gamma_error'):
            if o['ready']:metric(flatten({field:Q(0)}),a,field,key)
            else:
                if certificate(a,field,key)is not None:problem(key,field,'cold_normal_error_NA')
        if o['ready']and o['moments_sha256']!=a['moments_sha256']:note(key,'moments_sha256','different_permitted_source_chains')
    return index


def forecasts(coeff):
    ar=csvrows('forecasts');index={(r['branch'],r['block'],int(r['h']),r['ticker'],r['s']):r for r in ar}
    equal(len(ar),len(index),'forecasts','unique_keys')
    trace={(r['branch'],r['block'],22,r['ticker'],r['s']):r for r in load(HERE/'SOURCE_TRACE_INITIAL.jsonl.gz')}
    compared=set();author_seals=[];own_seals=load(HERE/'FROZEN_FORECAST216.jsonl.gz')
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,cut,stop in blocks(y):
            qq=queries(branch,block);mm=models(branch,block);ordered=[]
            for o in qq:
                key=branch,block,22,o['ticker'],o['s'];compared.add(key);r=index[key];a=o['answer'];f=mm[o['ticker']];c=coeff[branch,block,22,o['ticker']]
                for name in ('ready_T','ready_meta','active','identity_checked'):equal(a[name],flag(r[name]),key,name)
                equal(trace[key]['last_source_d'],r['d']or None,key,'d')
                for field in ('B','XP','T'):near(Q.from_float(o[field]),Q(r[field]),key,field,forecast=True)
                for field in ('z','z_next','zhat','eta'):
                    if a[field]is None:
                        equal(r[field],'',key,field+'_NA')
                        if not r[field+'_na_reason']:problem(key,field,'NA_reason')
                    else:near(a[field],Q(r[field]),key,field,forecast=True,strict=field in ('z','z_next'))
                if a['ready_T']:
                    for field in ('z','z_next'):
                        if not bits(a[field],float(r[field])):problem(key,field,'measured_RN64_exact',a[field],r[field])
                    equal(a['z_equals_next'],flag(r['next_equal']),key,'next_equal')
                else:equal(r['next_equal'],'',key,'next_equal_NA')
                for field,expected in [('var_z_positive',f.varz>0 if f.ready else None),('var_b_positive',f.varb>0 if f.ready else None),('beta_z_zero',f.betaJ[3]==0 if f.ready else None)]:equal(expected,flag(r[field]),key,field)
                for kind in ('mu','S','C'):
                    for i,m in enumerate(('R','J','E','L')):near(Q.from_float(a[kind][i]),Q(r[kind+'_'+m]),key,kind+'_'+m,forecast=True)
                for i,m in enumerate(('R','J','E','L')):equal(a['codes'][i],r['codeS_'+m],key,'codeS_'+m)
                prove(r,c,key);ordered.append(r)
            for kind in ('mu','S','C'):
                for m in ('R','J','E','L'):author_seals.append(seal(branch,block,kind+'_'+m,qq,[float(r[kind+'_'+m])for r in ordered]))
    equal(set(index),compared,'forecasts','complete_key_set');count('forecast_rows',len(compared))
    claimed={(r['branch'],r['block'],int(r['h']),r['rule']):r for r in csvrows('frozen')}
    own={(r['branch'],r['block'],22,r['rule']):r for r in own_seals}
    equal(len(claimed),216,'frozen','216_vectors')
    for r in author_seals:
        key=r['branch'],r['block'],22,r['rule'];c=claimed[key]
        equal(r['sha256'],c['sha256'],key,'author_value_SHA');equal(r['index_sha256'],c['index_sha256'],key,'author_index_SHA')
        equal(own[key]['index_sha256'],c['index_sha256'],key,'cross_index_SHA');equal(r['rows'],int(c['rows']),key,'rows')
    codes={(r['branch'],r['block'],int(r['h']),r['ticker'],r['s']):r for r in csvrows('codes')}
    equal(set(codes),set(index),'codes','keys')
    for key,c in codes.items():
        r=index[key]
        for field in ('codeS_R','codeS_J','codeS_E','codeS_L','ready_T','ready_meta','active'):equal(c[field],r[field],key,'codes_'+field)


def run():
    admit();c=coeffs();forecasts(c);finish('COMPARE_FORECAST_COEF',dict(stage='all_predictions_and_exact_parameters_checked'))

if __name__=='__main__':run()
