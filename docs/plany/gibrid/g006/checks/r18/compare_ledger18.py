"""All registered1728 rows, including structural blanks and explicit NA."""
from compare_tools18 import *
from read_own18 import load
from timeline import blocks
from compare_inputs18 import gain

KEY=('branch','block','h','kind','rule','ticker','estimate')
ALIASES={'qlike':'m17','mse_pred':'MSE_pred','mse_constant':'MSE_const','zero_fraction':'zero_mass'}


def key(r):return tuple(int(r[k])if k=='h'else r[k]for k in KEY)


def run():
    admit();auth=csvrows('R18_EARLY_LEDGER');own={key(r):r for r in load(HERE/'own_eval/R18_EARLY_LEDGER.jsonl.gz')}
    author={key(r):r for r in auth};equal(len(auth),1728,'ledger','1728_rows');equal(set(author),set(own),'ledger','registered_keys')
    cuts={(b,n):(c,e)for b,y in [('E2016',2016),('E2018',2018)]for n,c,e in blocks(y)}
    coverage={(r['branch'],r['block']):r for r in load(HERE/'own_eval/coverage.jsonl.gz')}
    coefficients={(r['branch'],r['block'],22,r['ticker']):r for r in load(HERE/'COEFFICIENTS_INITIAL.jsonl.gz')}
    author_coefficient_sha=checksum(AUTHOR/'coefficients.csv.gz')
    for k,a in author.items():
        o=own[k];b,bl,h,kind,rule,n,est=k;count('ledger_rows')
        for field in ('attempts','repeat'):equal(o[field],int(a[field]),k,field)
        for field in ('full_openings','test2019_openings'):equal(0,int(a[field]),k,field)
        certs=[field[:-7]for field,v in a.items()if field.endswith('_status')and v in ('exact','interval','NA')]
        if kind=='feature_diag'and a['reason']=='missing_feature_name':
            certs=['mse_pred','mse_constant','gain','residual_mse','zero_fraction','R2']
        for field in certs:
            if field in ('mean_gain_Y','mean_gain_D'):
                menu,pair=rule.split(':');new,base=pair.split('/');cut,stop=cuts[b,bl]
                ref=gain(b,bl,cut,stop,new,base,field[-1]);metric(ref,a,field,k);continue
            source=ALIASES.get(field,field)
            if kind=='contrast'and field=='within_gain':source='within'
            if kind=='stability'and field=='max_date_share':
                ref=own[(b,bl,h,'contrast',rule,'ALL','none')];metric(ref,a,field,k);continue
            if source+'_status'not in o:problem(k,field,'unmapped_registered_metric');continue
            metric(o,a,field,k,source)
        if kind in ('loss','source_reference'):equal(coverage[b,bl]['n_eval'],int(a['n']),k,'n')
        if kind=='mean_diag':
            equal(o['n_eval'],int(a['n']),k,'n')
            for field in ('mu_zero','clip_low','clip_high'):equal(o[field],int(a[field]),k,field)
        if kind=='contrast':
            for field in ('eligible_names','eligible_rows','changed_rows','up','down'):equal(o[field],int(a[field]),k,field)
            equal(o['max_date'],a['max_date']or None,k,'max_date')
        if kind=='name':equal(o['eligible_changed'],int(a['eligible_changed']),k,'eligible_changed')
        if kind=='price_diag':
            for field in ('n_eval','n_changed'):equal(o[field],int(a[field]),k,field)
            equal(o['price_status'],'available'if a['price_status']=='defined'else a['price_status'],k,'price_status')
        if kind=='stability':equal(o['max_date'],a['max_date']or None,k,'max_date')
        if kind=='feature_diag':
            for field,of in [('n','n'),('zero_residual','zero_count')]:equal(o[of],int(a[field])if a[field]else None,k,field)
        if kind=='fit':
            c=coefficients[b,bl,h,n]
            for field,of in [('n','N'),('n_dates','n_dates')]:equal(c[of],int(a[field]),k,field)
            equal(c['ready'],flag(a['ready']),k,'ready')
            for field in ('cut','last_s','last_tp','train_keys_sha256'):equal(c[field],a[field],k,field)
            equal(a['coefficient_file'],'coefficients.csv.gz',k,'coefficient_file')
            equal(author_coefficient_sha,a['coefficient_sha256'],k,'coefficient_artifact_SHA')
    finish('COMPARE_LEDGER',dict(rows=len(auth),attempts=sum(int(r['attempts'])for r in auth),replay=sum(int(r['repeat'])for r in auth)))

if __name__=='__main__':run()
