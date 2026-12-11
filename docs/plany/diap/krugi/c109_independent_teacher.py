"""Own C109 UNITEXCESS plus nominal financial-day utility; no author teacher."""
import pandas as pd
from c107_independent_teacher import unit_excess as full_reference
from c107_independent_teacher import window_excess
from c108_independent_teacher import prepare,policy_exit
from c108_independent_teacher import campaign as isolated_campaign
from c109_independent_fit import target_ticks


def utility(days):
    rows=days.to_dict('records') if isinstance(days,pd.DataFrame) else days
    result=[]
    for r in rows:
        active=bool(r['eksp']>0);win=bool(active and r['net']>0)
        result.append(dict(r,active=active,win=win,u=2*int(win)-int(active)))
    return result


def decorate(result):
    rows=utility(result['days']);u=sum(r['u'] for r in rows)
    answer=dict(result,U=u,U_ticks=1000000*u)
    answer['days']=pd.DataFrame(rows) if isinstance(result['days'],pd.DataFrame) else rows
    return answer


def unit_excess(raw,global_calendar,annual_rates,entry,exit,*,campaign_id=None):
    return decorate(window_excess(raw,global_calendar,annual_rates,entry,exit,campaign_id=campaign_id))


def reference_excess(raw,global_calendar,annual_rates,entry,exit):
    return decorate(full_reference(raw,global_calendar,annual_rates,entry,exit))


def campaign(source,entry,exit):
    result=decorate(isolated_campaign(source,entry,exit))
    result.update(nominal=result['N'],ticks=target_ticks([result['y_exc']])[0])
    return result
