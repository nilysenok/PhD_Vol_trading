"""Independent descriptive reductions of already verified fixed deep outputs."""
import math
import numpy as np
from .deep_verify_losses import close


def moments(data,reported):
    ready=np.asarray(data['ready'],bool);ok=np.asarray(data['ok'],bool);w=np.asarray(data['weights'])[ready]*ok[ready]
    def mean(a):return math.fsum(w*np.asarray(a))/math.fsum(w)
    def rms(a):return math.sqrt(mean(np.asarray(a)**2))
    c=data['components'];kernel=data['stationary'];mix=data['mixing']
    expected=dict(ready_rows=int(ready.sum()),ready_weight=math.fsum(w),
        stationary_ratio_S_H=kernel['level'][2]/kernel['level'][1],stationary_ratio_H_C=kernel['level'][1]/kernel['level'][0],
        cap_stationary_mean=mean(c['stationary']),cap_dynamic_mean=mean(c['residual']),
        cap_stationary_rms=rms(c['stationary']),cap_dynamic_rms=rms(c['residual']),
        gammaS_stationary_rms=rms(c['gamma_S_stationary']),gammaS_dynamic_rms=rms(c['gamma_S_residual']),
        terminal_TV_S_mean=mean(np.asarray(mix['terminal_TV'])[:,2]),
        terminal_reward_S_relative_rms=rms(np.asarray(mix['relative_reward_residual'])[:,2]))
    ww=np.asarray(data['weights'])*ok;b=np.asarray(data['contrasts']['CLJ']['cells']['logratio'])
    expected.update(C_LJ_mean_logratio=math.fsum((ww*b).flat),C_LJ_rms_logratio=math.sqrt(math.fsum((ww*b*b).flat)))
    for key,value in expected.items():close(reported[key],value)
    for label in ('SH','SK'):
        for field,array in data['contrasts'][label]['linear_component_gain'].items():
            close(reported['linear_components_'+label][field],math.fsum(array))


def target_carrier(summary):
    maps={c:{(r['branch'],r['name'],r['target_date']):r for r in rows} for c,rows in summary['target_episodes'].items()}
    assert all(set(m)==set(maps['CLJ']) for m in maps.values())
    result=[]
    for key,row in sorted(maps['CLJ'].items()):
        members={int(h):sorted(r['origin'] for r in rows) for h,rows in row['by_h'].items()}
        for mapping in maps.values():
            other={int(h):sorted(r['origin'] for r in rows) for h,rows in mapping[key]['by_h'].items()};assert other==members
        result.append(dict(branch=key[0],name=key[1],target_date=key[2],horizons='|'.join(map(str,sorted(members))),
            h1_members=len(members.get(1,[])),h5_members=len(members.get(5,[])),h22_members=len(members.get(22,[])),contrasts='CLJ|SH|SK'))
    return result
