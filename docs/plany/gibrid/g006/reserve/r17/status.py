"""Literal R17 support-vs-fit-failure and 3/4,9/12 branch gate."""
from fractions import Fraction as Q
from model import NAMES

MARGIN=Q(1,10**10)


def row_support(r):
    return bool(r['ready_meta'] and r['ready_T'] and r['var_b_positive'] and r['B']!=r['XP'])


def decision(rows,fits,contrasts,means,outer):
    if rows is None or any(not fits[n].ready for n in NAMES):
        return dict(status='unavailable',reason='no_eval_or_meta_dates')
    q=[r for r in rows if row_support(r)]
    u=[r for r in q if not r['eta_zero']]
    if not q:return dict(status='unavailable',reason='Q_empty')
    if not u:return dict(status='unavailable',reason='U_empty')
    names={r['ticker'] for r in u}
    if outer and len(names)<9:
        return dict(status='insufficient_support',reason='U_names_lt9',novel_names=len(names))
    failed=[];winner_sets=[]
    for base,key in (('S0','0'),('SE','E')):
        c,named,_=contrasts['S1',base]
        if (c['D']-MARGIN).sign()<=0:failed.append(base+':D')
        if c['J'].sign()<=0:failed.append(base+':J')
        if c['eligible_gain'].sign()<=0:failed.append(base+':eligible_gain')
        for field in ('mean_gain_Y','mean_gain_D'):
            if c[field].sign()<=0:failed.append(base+':'+field)
        if outer:
            if c['within_gain'].sign()<=0:failed.append(base+':within_gain')
            if c['without_max'].sign()<=0:failed.append(base+':without_max')
        wins={name for name,v in named.items() if v['eligible_changed'] and
              (v['mean_gain']-MARGIN).sign()>0}
        winner_sets.append(wins)
    common=set.intersection(*winner_sets)
    if outer and len(common)<9:failed.append('common_changed_winning_names_lt9')
    return dict(status='fail' if failed else 'pass',reason=','.join(failed) or 'all_conditions',
                novel_names=len(names),common_winners=len(common))


def verdict(decisions):
    result=[]
    for branch,required,count in (('E2016',3,4),('E2018',9,12)):
        sub=[r for r in decisions if r['branch']==branch]
        out=[r for r in sub if r['outer']]
        inner=[r for r in sub if not r['outer']]
        if len(out)!=1 or len(inner)!=count:raise ValueError('18-block contract')
        supported=sum(r['status'] in ('pass','fail') for r in inner)
        passed=sum(r['status']=='pass' for r in inner)
        if out[0]['status']=='unavailable' or supported<required:state='unavailable'
        elif out[0]['status']=='insufficient_support':state='insufficient_support'
        elif out[0]['status']!='pass' or passed<required:state='fail'
        else:state='pass'
        result.append(dict(branch=branch,status=state,supported=supported,passes=passed,required=required))
    states=[r['status'] for r in result]
    allstate='pass' if states==['pass','pass'] else 'unavailable' if 'unavailable' in states else 'insufficient_support' if 'insufficient_support' in states else 'fail'
    result.append(dict(branch='ALL',status=allstate))
    return result
