"""Reconstruct the numerical filters and require explicit review after any pass."""
import json
import math


def need(test, message):
    if not test:
        raise ValueError(message)


def classify(rec, limits):
    bad, gaps = [], []

    def positive(test, name):
        if test is None or not test > 0:
            bad.append(name)

    scores = rec['metrics']
    k0, k1 = (rec['controls'][k] for k in ('K0','K1'))
    a = scores['close']['full']['sharpe']
    b = scores['next']['full']['sharpe']
    for h in ('h1','h2','full'):
        positive(scores['close'][h]['sharpe'],'close_sharpe_'+h)
    if a is None or b is None or 2*b<a:
        bad.append('next_sharpe')
    for h in ('h1','h2'):
        for name,c in (('K0',k0),('K1',k1)):
            support = c['coverage'][h]
            need(support['stocks']==len(support['tickers']),name+' stocks')
            if support['months']<12 or support['stocks']<3:
                gaps.append(name+'_coverage_'+h)
        monthly = k0['coverage'][h]['pp']
        if monthly is not None:
            positive(monthly,'K0_monthly_effect_'+h)
        positive(k0['metrics_delta']['main'][h]['ret'],'K0_annual_return_'+h)
        positive(k1['trading_delta_pp']['main'][h],'K1_trading_delta_'+h)
        positive(k1['decomposition'][h]['added_less_removed_pp'],'K1_added_less_removed_'+h)
        equal = k0['equal_exposure'][h]['delta_pp']
        if equal is None:
            gaps.append('K0_equal_exposure_'+h)
        elif equal<0:
            bad.append('K0_equal_exposure_'+h)
        for scenario in ('both','main_double_fee','both_double_fee','entry','exit'):
            prefix = '' if scenario in ('entry','exit') else 'K0_'
            positive(k0['trading_delta_pp'][scenario][h],prefix+scenario+'_'+h)
    positive(min(k0['omit_year_pp'].values()),'K0_omit_year')
    if min(k0['omit_ticker_pp'].values())<0:
        bad.append('K0_omit_ticker')
    for pos,key in ((2,'q2'),(3,'q3'),(5,'q5'),(167,'q167')):
        x = limits[key]
        need(math.isfinite(x) or x==-math.inf,'invalid statistic')
        need((x>0)==(limits['nonpositive']<pos),'bootstrap sign '+key)
        need((x==-math.inf)==(limits['empty']>=pos),'empty half '+key)
    need(0<=limits['empty']<=limits['nonpositive']<=10000,'bootstrap counts')
    if min(limits['q5'],limits['q167'])<=0:
        bad.append('K0_bootstrap')
    if max(rec['daily_capital_peak'].values())>1+1e-12:
        bad.append('daily_capital')
    if rec['u6']['blocked']:
        bad.append('U6')
    need(sorted(rec['fail'])==sorted(bad),('fail',bad,rec['fail']))
    need(sorted(rec['insufficient'])==sorted(gaps),('insufficient',gaps,rec['insufficient']))
    need(rec['passes_numeric'] is (not bad and not gaps),'passes_numeric')
    return 'INSUFFICIENT' if gaps else 'REJECT' if bad else 'NUMERIC_PASS'


def outcome(states):
    need(set(states)==set('ABC'),'candidate set')
    allowed = ('ADVANCE','REJECT','INSUFFICIENT','NUMERIC_PASS')
    need(all(s in allowed for s in states.values()),'unknown outcome')
    if 'NUMERIC_PASS' in states.values():
        return 'REVIEW'
    return next(s for s in allowed if s in states.values())


PREFIX = 'Решение по численным проходам '


def unique(pairs):
    need(len(dict(pairs))==len(pairs),'duplicate decisions')
    return dict(pairs)


def decide(states,review,levels=None):
    need('## Разбор тройки' in review,'review')
    body = review.split('## Разбор тройки',1)[1]
    need(bool(body.strip()),'empty review')
    lines = [line[len(PREFIX):] for line in body.splitlines() if line.startswith(PREFIX)]
    pending = {key for key,v in states.items() if v=='NUMERIC_PASS'}
    need(len(lines)==int(bool(pending)),'missing or unexpected decision')
    resolved = states.copy()
    if pending:
        evidence = json.loads(lines[0],object_pairs_hook=unique)
        need(isinstance(evidence,dict) and set(evidence)==pending,'missing or extra candidate')
        for k,r in evidence.items():
            need(isinstance(r,dict) and set(r)=={'decision','reason','card'},'decision fields')
            need(r['decision'] in ('ADVANCE','REJECT','INSUFFICIENT'),'decision')
            need(isinstance(r['reason'],str) and r['reason'].strip(),'no rationale')
            need(r['card'] in ('PASS','FAIL','INSUFFICIENT'),'card requirements')
            need(levels is not None and type(levels[k]) is bool,'four levels')
            expected = ('INSUFFICIENT' if r['card']=='INSUFFICIENT' else
                        'ADVANCE' if levels[k] and r['card']=='PASS' else 'REJECT')
            need(r['decision']==expected,'inconsistent with levels or card requirements')
            resolved[k] = r['decision']
    return outcome(resolved)
