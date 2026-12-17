"""Descriptive moments of completed diagnostic arrays, never new model scores."""
import numpy as np


def outer_mechanism(value, branch, h):
    ready, ok, weights = (np.array(value[k]) for k in ('ready', 'ok', 'weights'))
    w = weights[ready]*ok[ready]
    mean = lambda a: float(np.sum(w*np.array(a))/w.sum())
    rms = lambda a: float(np.sqrt(np.sum(w*np.array(a)**2)/w.sum()))
    c, kernel, mixing = value['components'], value['stationary'], value['mixing']
    result = dict(branch=branch, h=h, ready_rows=int(ready.sum()), ready_weight=float(w.sum()),
        stationary_ratio_S_H=kernel['level'][2]/kernel['level'][1],
        stationary_ratio_H_C=kernel['level'][1]/kernel['level'][0],
        cap_stationary_mean=mean(c['stationary']), cap_dynamic_mean=mean(c['residual']),
        cap_stationary_rms=rms(c['stationary']), cap_dynamic_rms=rms(c['residual']),
        gammaS_stationary_rms=rms(c['gamma_S_stationary']), gammaS_dynamic_rms=rms(c['gamma_S_residual']),
        terminal_TV_S_mean=mean(np.array(mixing['terminal_TV'])[:, 2]),
        terminal_reward_S_relative_rms=rms(np.array(mixing['relative_reward_residual'])[:, 2]))
    for contrast in ('SH', 'SK'):
        result['linear_components_'+contrast] = {k:float(np.array(v).sum()) for k, v in
            value['contrasts'][contrast]['linear_component_gain'].items()}
    b = np.array(value['contrasts']['CLJ']['cells']['logratio'])
    result.update(C_LJ_mean_logratio=float((weights*b*ok).sum()),
                  C_LJ_rms_logratio=float(np.sqrt((weights*b*b*ok).sum())))
    return result


def episode_rows(episode_maps):
    """All three contrasts have the same actual-event carrier; keep identity once."""
    def key(e):
        return (e['branch'], e['name'], e['target_date'])
    maps = {contrast: {key(e):e for e in events} for contrast, events in episode_maps.items()}
    base = maps['CLJ']; result = []
    for contrast, mapping in maps.items():
        if set(mapping) != set(base):
            raise ValueError('CONTRAST_EVENT_DOMAIN_DIFFERS:'+contrast)
    for identity, event in sorted(base.items()):
        members = {h:sorted(r['origin'] for r in rows) for h, rows in event['by_h'].items()}
        for contrast, mapping in maps.items():
            other = {h:sorted(r['origin'] for r in rows) for h, rows in mapping[identity]['by_h'].items()}
            if other != members:
                raise ValueError('CONTRAST_EVENT_MEMBERS_DIFFER:'+contrast)
        result.append(dict(branch=identity[0], name=identity[1], target_date=identity[2],
            horizons='|'.join(map(str, event['horizons'])),
            h1_members=len(members.get('1', [])), h5_members=len(members.get('5', [])),
            h22_members=len(members.get('22', [])), contrasts='|'.join(sorted(maps))))
    return result
