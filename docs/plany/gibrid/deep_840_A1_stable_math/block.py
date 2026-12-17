"""Recovery adapter: same frozen block algebra, stable short contractions. Never opens files."""
import numpy as np
from .stationary import kernel_audit, feature_split, physical_levels
from .attribution import head_components, refit_components, policy_zero
from .losses import m17, cells, profiles, concentration, episode_registry, transfer
from ..deep_840_A1.mixing import terminal


def source_audit(quote, head):
    cut = quote['cut']
    result = dict(cut=str(cut), process_ready=bool(quote['process_ready']),
                  head_policy=str(head['head_policy']))
    for field in ('counts', 'active', 'ell', 'state_cold', 'filtered_counts',
                  'civil_counts', 'pair_D', 'pi', 'pair_i', 'pair_next_date',
                  'pair_e', 'pair_age', 'pair_en', 'pair_reward', 'pair_weight'):
        if 'process_'+field in quote:
            result['raw_process_'+field] = np.asarray(quote['process_'+field]).copy()
    if 'process_pair_next_date' in quote:
        dates = np.asarray(quote['process_pair_next_date'])
        if not (dates < cut).all():
            raise ValueError('RAW_PROCESS_FUTURE_PAIR')
        result['raw_process_pairs'] = len(dates)
    if len(quote['train_s']) and not (quote['train_v'][:, 2] < cut).all():
        raise ValueError('NATIVE_TEACHER_IMMATURE')
    result.update(native_teacher_rows=len(quote['train_s']),
        native_teacher_origin_days=len(np.unique(quote['train_s'])),
        native_teacher_counts=np.bincount(quote['train_i'], minlength=17),
        native_fit_selected_rows=len(head['fit_take']),
        native_teacher_clock='all3 target dates mature strictly before cut',
        raw_process_clock='pair next_date strictly before cut')
    return result


def analyze_block(quote, head, y, actual_target_dates):
    """No refit. The caller must obtain separate actual-read authorization first.

    quote is a1_quotes840 output, head is a1_fit840 output; y/v are the fixed
    quality-release M17 target matrix and actual target-date matrix, not a
    re-created/selected target mask. Returns data, not candidate forecasts.
    """
    for field in ('tag', 'block', 'h', 'cut', 'names', 's', 'query_LJ', 'query_x', 'query_ready'):
        np.testing.assert_array_equal(quote[field], head[field])
    if str(quote['tag']) not in ('full', 'T2019') or int(quote['h']) not in (1, 5, 22):
        raise ValueError('FIXED_DEV_BRANCH_H_ONLY')
    y, v = np.asarray(y), np.asarray(actual_target_dates)
    if y.shape != head['query_LJ'].shape or v.shape != y.shape or np.isnat(v[y > 0]).any():
        raise ValueError('EXACT_RELEASED_TARGET_DOMAIN_REQUIRED')
    ok, weights = m17(y)
    s = np.broadcast_to(np.asarray(quote['s'])[:, None], y.shape)
    if np.isnat(s).any() or (s[ok] >= v[ok]).any():
        raise ValueError('ORIGIN_TARGET_CLOCK')
    source = source_audit(quote, head)
    source.update(query_state=np.asarray(quote['query_state']).copy(),
                  query_last_date=np.asarray(quote['query_last_date']).copy())
    result = dict(source=source, source_model_admission=False, new_fits=0,
                  stationary=None, components=None, contrasts={})
    ready = np.asarray(quote['query_ready'], bool)
    policy = str(head['head_policy'])
    if policy == 'FULL' and not bool(quote['process_ready']):
        raise ValueError('FULL_HEAD_WITHOUT_READY_PROCESS')
    if bool(quote['process_ready']):
        kernel = {k[len('process_kernel_'):]: value for k, value in quote.items()
                  if k.startswith('process_kernel_')}
        audit = kernel_audit(kernel)
        result['stationary'] = audit
        positive = np.isfinite(quote['process_ell']) & (quote['process_ell'] > 0)
        result['physical_stationary_levels'] = dict(names=np.asarray(quote['names'])[positive],
            levels=physical_levels(audit['level'], np.asarray(quote['process_ell'])[positive]))
        if ready.any():
            weekdays = (quote['s'].astype('datetime64[D]').astype(np.int64)+3) % 7
            pi = np.asarray(quote['process_pi'])[:, weekdays].T
            ell = np.broadcast_to(np.asarray(quote['process_ell']), y.shape)
            result['mixing'] = terminal(audit, np.asarray(quote['query_state'])[ready],
                pi[ready], ell[ready], int(quote['h']))
            np.testing.assert_allclose(result['mixing']['issued_formula'],
                quote['query_mu'][ready], atol=1.e-12, rtol=1.e-12)
            split = feature_split(np.asarray(quote['query_mu'])[ready], audit['level'])
            np.testing.assert_allclose(split['finite'], np.asarray(quote['query_x'])[ready, 1:], atol=1.e-12, rtol=0.)
            if policy == 'FULL':
                index = np.broadcast_to(np.arange(17), y.shape)[ready]
                result['components'] = head_components(head, head['query_x'][ready], split, index)
                result['refit_components'] = refit_components(head, head['query_x'][ready], index)
                for label, a, b in (('SK', 2, 3), ('SH', 2, 1)):
                    derived = result['components' if label == 'SK' else 'refit_components']['actual']
                    expected = np.log(head['forecasts'][a][ready]/head['forecasts'][b][ready])
                    np.testing.assert_allclose(derived, expected, atol=1.e-12, rtol=0.)
    if policy != 'FULL':
        result['components'] = policy_zero(y.shape, policy)
        np.testing.assert_array_equal(head['forecasts'][1], head['forecasts'][2])
        np.testing.assert_array_equal(head['forecasts'][2], head['forecasts'][3])
    for label, a, b in (('SH', 2, 1), ('SK', 2, 3), ('CLJ', 0, None)):
        candidate = head['forecasts'][a]
        control = head['query_LJ'] if b is None else head['forecasts'][b]
        detail = cells(y, candidate, control, weights, ok)
        groups = {name: profiles(y, candidate, control, weights, ok, clock)
                  for name, clock in (('origin', s), ('target_date', v))}
        transfer_rows = [dict(**row, branch=str(quote['tag']), block=str(quote['block']),
            h=int(quote['h']), contrast=label, grouping=name)
            for name, rows in groups.items() for row in rows]
        events = [dict(branch=str(quote['tag']), name=str(quote['names'][i]),
            target_date=str(v[t, i]), origin=str(s[t, i]), h=int(quote['h']),
            gain=float(detail['gain'][t, i])) for t, i in zip(*np.where(ok))]
        result['contrasts'][label] = dict(cells=detail, groups=groups,
            transfer_rows=transfer(transfer_rows), event_records=events,
            episodes=episode_registry(events),
            concentration={name: concentration(rows) for name, rows in groups.items()})
        if policy == 'FULL' and label != 'CLJ':
            component = result['components' if label == 'SK' else 'refit_components']
            fields = ('stationary', 'residual') if label == 'SK' else (
                'private', 'common', 'gamma_C_change', 'gamma_H_change', 'gamma_S', 'cap_residual')
            eligible = ok[ready]
            slope = weights[ready]*(detail['rho'][ready]-1)
            gains = {key: np.where(eligible, slope*component[key], 0.) for key in fields}
            np.testing.assert_allclose(sum(gains.values()).sum(), detail['linear_gain'].sum(), atol=1.e-11, rtol=0.)
            result['contrasts'][label]['linear_component_gain'] = gains
    result.update(ok=ok, ready=ready, weights=weights, origin=s, target_date=v)
    return result
