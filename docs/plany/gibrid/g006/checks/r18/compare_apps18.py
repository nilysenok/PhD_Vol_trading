"""All R18 registered tables, source support, immutable manifests and NA."""
import ast
from collections import Counter
from compare_tools18 import *
from read_own18 import load,queries,models
from timeline import blocks
from stats18 import Qh
from compare_inputs18 import means
from evaluate18 import labelled
from pipeline18 import eval_mask
from source18 import independent_teacher


def k(r,fields):return tuple(int(r[f])if f=='h'else r[f]for f in fields)


def tables():
    own=load(HERE/'own_eval/R18_EARLY_LEDGER.jsonl.gz')
    for name,kind,fields in [('feature_prediction','feature_diag',('branch','block','h')),('price_diagnostics','price_diag',('branch','block','h','menu','comparison','estimate'))]:
        rows=csvrows(name);seen=set()
        for a in rows:
            key=k(a,fields);seen.add(key);count(name+'_rows')
            rule='z_hat/z_bar'if kind=='feature_diag'else a['menu']+':'+a['comparison']
            o=next(r for r in own if r['branch']==a['branch']and r['block']==a['block']and r['kind']==kind and r['rule']==rule and r['estimate']==a.get('estimate','none'))
            metric_names=['mse_pred','mse_constant','gain','residual_mse','zero_fraction','R2']if kind=='feature_diag'else['meanDhat','MSE_price','bias_price','sum_d2','changed_mass']
            aliases={'mse_pred':'MSE_pred','mse_constant':'MSE_const','zero_fraction':'zero_mass'}
            for field in metric_names:metric(o,a,field,(name,*key),aliases.get(field,field))
            counts=[('n','n'),('zero_residual','zero_count')]if kind=='feature_diag'else[('n_eval','n_eval'),('n_changed','n_changed')]
            for af,of in counts:equal(o[of],int(a[af])if a[af]else None,(name,*key),af)
            if kind=='price_diag':equal(o['price_status'],'available'if a['price_status']=='defined'else a['price_status'],(name,*key),'price_status')
        equal(len(rows),18 if kind=='feature_diag'else 432,name,'registered_rows');equal(len(rows),len(seen),name,'unique_keys')
    ar=csvrows('dates');own_dates={k(r,('branch','block','h','menu','comparison','tp')):r for r in load(HERE/'own_eval/dates.jsonl.gz')}
    equal(len(ar),len(own_dates),'dates','rows')
    for a in ar:
        key=k(a,('branch','block','h','menu','comparison','tp'));metric(own_dates[key],a,'D',('dates',*key));count('dates_rows')
    for table,fields in [('decision',('branch','block','h')),('verdict',('branch',))]:
        own_rows={k(r,fields):r for r in load(HERE/'own_eval'/(table+'.jsonl.gz'))};ar=csvrows(table)
        equal(len(ar),len(own_rows),table,'rows')
        for a in ar:
            key=k(a,fields);o=own_rows[key];equal(o['status'],a['status'],key,'status')
            for field in ('novel_names','common_winners')if table=='decision'else('supported','passes','required'):
                equal(o.get(field),int(a[field])if a[field]else None,key,field)
            if table=='decision'and o.get('reason')!=a['reason']:note(key,'reason','different_explanatory_labels_same_status')
            count(table+'_rows')


def support():
    author={k(r,('stage','branch','block','h')):r for r in csvrows('coverage')};equal(len(author),36,'coverage','rows')
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for bl,cut,stop in blocks(y):
            qq=queries(branch,bl);mm=models(branch,bl);teacher=independent_teacher(cut)
            q=[r for r in qq if Qh(r)];u=[r for r in q if r['answer']['eta']!=0 and r['answer']['z']!=r['answer']['z_next']]
            common=dict(n_query=len(qq),n_readyT=sum(r['answer']['ready_T']for r in qq),n_ready_meta=sum(r['answer']['ready_meta']for r in qq),n_active=sum(r['answer']['active']for r in qq),n_Qh=len(q),n_Uh=len(u),n_Uh_names=len({r['ticker']for r in u}))
            prepared=dict(minimum_dates=min(f.dates for f in mm.values()),component_direct=teacher.n_dates,component_transitions=teacher.n_trans,**common)
            key='prepare',branch,bl,22;a=author[key]
            for field,v in prepared.items():equal(v,int(a[field]),key,field)
            equal(all(f.ready for f in mm.values()),flag(a['fit_all']),key,'fit_all');equal(bl==str(y),flag(a['outer']),key,'outer')
            ll,actual=labelled(qq,stop);rr=[r for r in ll if eval_mask(r,cut,stop)]
            eq=[r for r in rr if Qh(r)];eu=[r for r in eq if r['answer']['eta']!=0 and r['answer']['z']!=r['answer']['z_next']]
            evaluated=dict(n_eval=len(rr),n_Q=len(eq),n_U=len(eu),n_U_names=len({r['ticker']for r in eu}),**common)
            key='evaluate',branch,bl,22;a=author[key]
            for field,v in evaluated.items():equal(v,int(a[field]),key,field)
            good={(r['ticker'],r['s'])for r in rr};counts=Counter('no_s'if(r['ticker'],r['s'])not in actual else'ok'if(r['ticker'],r['s'])in good else'unknown'for r in qq)
            equal(dict(counts),ast.literal_eval(a['label_counts']),key,'label_counts');count('coverage_rows',2)
    prep=csvrows('coverage_prepare');equal(len(prep),18,'coverage_prepare','rows')
    for r in prep:
        key=k(r,('stage','branch','block','h'));ref=author[key]
        for field,v in r.items():equal(ref[field],v,key,'prepare_duplicate_'+field)


def manifests():
    allowed={'FORECAST_SEAL.json.gz','PREPARATION.json.gz'}|{name+'.csv.gz'for name in ['R18_EARLY_LEDGER','codes','coefficients','coverage','coverage_prepare','dates','decision','feature_prediction','forecasts','frozen','price_diagnostics','verdict']}
    rows=csvrows('manifest');equal({r['file']for r in rows},allowed,'manifest','fixed_whitelist')
    for r in rows:
        if r['file']not in allowed:problem('manifest',r['file'],'forbidden_route_not_followed');continue
        equal(checksum(AUTHOR/r['file']),r['sha256'],'manifest',r['file']);count('manifest_files')
    for name in allowed:
        with(AUTHOR/name).open('rb')as f:header=f.read(10)
        equal(header[4:8],b'\0'*4,'gzip',name+'_mtime');equal(header[3]&8,0,'gzip',name+'_no_filename')


def run():
    admit();tables();support();manifests();finish('COMPARE_APPLICATIONS',dict(stage='all_registered_applications_and_manifests'))

if __name__=='__main__':run()
