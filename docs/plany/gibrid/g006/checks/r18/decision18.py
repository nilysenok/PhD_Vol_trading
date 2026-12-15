"""Exactly the global R18+A hierarchy; no substitute criteria."""
from fractions import Fraction as Q
from stats18 import weighted,structural,Qh,common_winners
from timeline import blocks
from composition import NAMES


def decision(rows,models,contrasts,means,outer):
    fit_all=all(models[n].ready for n in NAMES)
    if weighted(rows)is None:return dict(status='unavailable',reason='empty_eval_name',novel_names=None,common_winners=None)
    status=structural(rows,fit_all,outer)
    if status!='available':return dict(status=status,reason='missing_structural_support',novel_names=None,common_winners=None)
    novel={r['ticker']for r in rows if Qh(r)and r['answer']['eta']!=0 and r['answer']['z']!=r['answer']['z_next']}
    wins=common_winners(rows)
    ok=True
    for base in ('R','E','L'):
        v=contrasts['S','J',base]
        ok&=(v['m17']-Q(1,10**10)).sign()>0 and v['J'].sign()>0 and v['eligible_gain'].sign()>0
        for field in ('MSE_Y','MSE_D'):ok&=(means[base][field]-means['J'][field]).sign()>0
        if outer:ok&=v['within'].sign()>0 and v['without_largest'].sign()>0
    if outer:ok&=len(wins)>=9
    return dict(status='pass'if ok else'fail',reason=''if ok else'economic_criteria',novel_names=len(novel),common_winners=len(wins))


def verdict(decisions):
    result=[]
    for branch,y,need in [('E2016',2016,3),('E2018',2018,9)]:
        rows=[r for r in decisions if r['branch']==branch]
        if len(rows)!=(5 if y==2016 else 13):raise ValueError('all18 decisions required')
        outer=next(r['status']for r in rows if r['block']==str(y))
        inner=[r['status']for r in rows if r['block']!=str(y)]
        supported=sum(s in ('pass','fail')for s in inner);passes=inner.count('pass')
        if outer=='unavailable'or supported<need:s='unavailable'
        elif outer=='insufficient_support':s=outer
        elif outer!='pass'or passes<need:s='fail'
        else:s='pass'
        result.append(dict(branch=branch,status=s,supported=supported,passes=passes,required=need))
    order={'unavailable':0,'insufficient_support':1,'fail':2,'pass':3}
    result.append(dict(branch='ALL',status=min((r['status']for r in result),key=order.__getitem__)))
    return result
