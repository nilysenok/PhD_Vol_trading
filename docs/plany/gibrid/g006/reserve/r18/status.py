"""One common preliminary barrier; separate final availability and success."""
from fractions import Fraction as Q
from constants import NAMES

MARGIN=Q(1,10**10)


def row_q(row):
    return bool(row['ready_meta'] and row['ready_T'] and row['var_z_positive'] and row['B']!=row['XP'])


def row_u(row):return row_q(row) and row['eta_zero'] is False and row['next_equal'] is False


def preliminary(support):
    details=[]
    for branch,required,count in (('E2016',3,4),('E2018',9,12)):
        part=[r for r in support if r['branch']==branch]
        inner=[r for r in part if not r['outer']];outer=[r for r in part if r['outer']]
        if len(inner)!=count or len(outer)!=1:raise ValueError('18-block contract')
        supported=sum(r['fit_all'] and r['n_Uh']>0 for r in inner)
        reasons=[]
        if not outer[0]['fit_all']:reasons.append('outer_meta_dates')
        if outer[0]['n_Uh_names']<9:reasons.append('outer_Uh_names')
        if supported<required:reasons.append('inner_joint_support')
        details.append(dict(branch=branch,admitted=not reasons,supported=supported,required=required,reason=','.join(reasons)))
    return all(r['admitted'] for r in details),details


def decision(rows,fits,contrasts,outer):
    if rows is None or any(not fits[n].ready for n in NAMES):
        return dict(status='unavailable',reason='no_eval_or_meta_dates',novel_names=None,common_winners=None)
    q=[r for r in rows if row_q(r)];u=[r for r in rows if row_u(r)]
    if not q:return dict(status='unavailable',reason='Q_empty',novel_names=0,common_winners=None)
    if not u:return dict(status='unavailable',reason='U_empty',novel_names=0,common_winners=None)
    novel=len({r['ticker'] for r in u})
    if outer and novel<9:return dict(status='insufficient_support',reason='U_names_lt9',novel_names=novel,common_winners=None)
    failed=[];winner_sets=[]
    for base in ('R','E','L'):
        c,names,_=contrasts['S_J','S_'+base]
        if (c['D']-MARGIN).sign()<=0:failed.append(base+':D')
        for field in ('J_cov','eligible_gain','mean_gain_Y','mean_gain_D'):
            if c[field].sign()<=0:failed.append(base+':'+field)
        if outer:
            for field in ('within_gain','without_max'):
                if c[field].sign()<=0:failed.append(base+':'+field)
        winner_sets.append({n for n,v in names.items() if v['eligible_changed'] and (v['mean_gain']-MARGIN).sign()>0})
    common=set.intersection(*winner_sets)
    if outer and len(common)<9:failed.append('common_changed_winning_names_lt9')
    return dict(status='fail' if failed else 'pass',reason=','.join(failed) or 'all_conditions',
                novel_names=novel,common_winners=len(common))


def verdict(decisions):
    result=[]
    for branch,required,count in (('E2016',3,4),('E2018',9,12)):
        part=[r for r in decisions if r['branch']==branch]
        inner=[r for r in part if not r['outer']];outer=[r for r in part if r['outer']]
        if len(inner)!=count or len(outer)!=1:raise ValueError('18-block contract')
        supported=sum(r['status'] in ('pass','fail') for r in inner);passes=sum(r['status']=='pass' for r in inner)
        if outer[0]['status']=='unavailable' or supported<required:state='unavailable'
        elif outer[0]['status']=='insufficient_support':state='insufficient_support'
        elif outer[0]['status']!='pass' or passes<required:state='fail'
        else:state='pass'
        result.append(dict(branch=branch,status=state,supported=supported,passes=passes,required=required))
    states=[r['status'] for r in result]
    result.append(dict(branch='ALL',status=next((s for s in ('unavailable','insufficient_support','fail') if s in states),'pass')))
    return result
