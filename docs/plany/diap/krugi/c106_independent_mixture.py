"""Own C106 per-paper real coordinator from immutable own shadow outputs."""
import copy
import numpy as np
import pandas as pd
from c104_independent_patterns import prepare
from c106_independent_mix import initial,admit,transition


def simulate(raw,first,second,alpha_table):
    b = prepare(raw)['bars'];s = initial();cap = None;pending = {};positions = np.zeros(len(b))
    decisions = {};directives = {};journal = [];masks = [];intents_log = [];participation = [];netting = [];campaigns = [];current = None
    alpha = {pd.Timestamp(r.day):{0:r.a0,1:r.a1,2:r.a2} for r in alpha_table.itertuples()}
    for e,shadow in enumerate((first,second),1):
        for r in shadow['decisions'].to_dict('records'):
            decisions.setdefault(r['bar'],[]).append(dict(r,expert=e))
        for r in shadow['directives'].to_dict('records'):
            directives.setdefault(r['bar'],[]).append(dict(r,expert=e))
    for i,row in b.iterrows():
        weights = alpha[row.den];old = s['x'];batch = [];old_masks=dict(s['participants']);due=cap is not None and row.vremya>=cap
        for d in directives.get(i,[]):
            item = copy.deepcopy(d)
            item['admission_intent'] = bool(pending.get((item['expert'],item['campaign_id']),False))
            batch.append(item)
        s,turn = transition(s,batch,weights,row.vremya,bool(row.get('zapret_div',False)),due)
        pending = {};positions[i]=s['x']
        if old==0 and s['x']>0:
            cap=row.den+pd.Timedelta(hours=18)
            current=dict(campaign_id='mixture|'+str(first['positions'].ticker.iloc[0])+'|'+row.vremya.isoformat(),
                         entry_time=row.vremya,entry_bar=i,entry_price=float(row.open),exit_time=pd.NaT,fees=0.)
            campaigns.append(current)
        if turn:
            fee=.0005*turn;current['fees']+=fee
            journal.append(dict(bar=i,timestamp=row.vremya,old_x=old,x=s['x'],delta_x=s['x']-old,fee=fee,
                price=float(row.open),campaign_id=current['campaign_id'],reason='cap' if due else 'netted_target'))
            netting.append(dict(bar=i,actual_turnover=turn,actual_fee=fee,
                shadow_turnover=sum(abs(d['position']-d['old_position']) for d in batch)))
        if old>0 and s['x']==0:
            cap=None;current.update(exit_time=row.vremya,exit_bar=i,exit_price=float(row.open));current=None
        for d in batch:
            e=d['expert']
            if old_masks[e]!=s['participants'][e] or d['executed'] or d['admission_intent']:
                participation.append(dict(bar=i,expert=e,campaign_id=d['campaign_id'],kind=d['kind'],
                    before=old_masks[e],after=s['participants'][e],admission_intent=d['admission_intent'],executed=d['executed']))
        masks.append(dict(bar=i,timestamp=row.vremya,participant1=s['participants'][1],participant2=s['participants'][2],blocked_day=s['blocked_day'],a0=weights[0],a1=weights[1],a2=weights[2]))
        events = decisions.get(i,[])
        if events:
            group = [dict(d,entry_eligible=d['entry_eligible'] and d.get('entry_requested',False) and row.den.year>=2015) for d in events]
            s,intents = admit(s,group,weights,row.decision_time)
            intents_log.extend(dict(bar=i,timestamp=row.decision_time,expert=d['expert'],campaign_id=d['campaign_id'],admission_intent=intents[d['expert']],first_union_time=s['first_union_time']) for d in group)
            pending = {(d['expert'],d['campaign_id']):intents[d['expert']] for d in group if intents[d['expert']]}
    return dict(position=positions,ledger=pd.DataFrame(journal),masks=pd.DataFrame(masks),
                intents=pd.DataFrame(intents_log),participation=pd.DataFrame(participation),
                netting=pd.DataFrame(netting),campaigns=pd.DataFrame(campaigns),alpha=alpha_table.copy(deep=True))
