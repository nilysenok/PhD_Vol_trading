"""Registered metadata only; no source reader and no historical observations."""
from datetime import date


def blocks():
    out = []
    for branch, outer in [('E2016', 2016), ('E2018', 2018)]:
        for year in range(2015, outer):
            for quarter in range(1, 5):
                month = 3 * quarter - 2
                cut = date(year, month, 1)
                stop = date(year + 1, 1, 1) if quarter == 4 else date(year, month + 3, 1)
                out.append(dict(branch=branch, block=f'{year}Q{quarter}', cut=cut.isoformat(), stop=stop.isoformat(), outer=False))
        out.append(dict(branch=branch, block=str(outer), cut=date(outer, 1, 1).isoformat(), stop=date(outer + 1, 1, 1).isoformat(), outer=True))
    assert len(out) == 18
    return out


SCHEMAS = {
    'ISSUANCE': {
        'key': ['branch', 'block', 's', 'ticker', 'policy'],
        'fields': ['u', 'target_idx', 'B_hex', 'X_hex', 'mu_old_hex', 'source_cut',
                   'public_ready', 'z_interval', 'delta_ideal_interval', 'pi_ideal_interval',
                   'pi_saved_hex', 'delta_saved', 'five_balances_ideal', 'five_balances_saved',
                   'complement_saved_residual', 'rounding_a_coefficient', 'rounding_l_coefficient'],
        'forbidden_until_disclosure': ['v', 'Y', 'R', 'P', 'future_donor_mask']},
    'LABELS': {
        'key': ['branch', 'block', 's', 'ticker'],
        'fields': ['target_idx', 'v', 'received', 'Y', 'validity', 'reason', 'R', 'P']},
    'PARAMETERS': {
        'key': ['branch', 'cut', 'ticker', 'model'],
        'fields': ['training_pairs', 'distinct_targets', 'centers_interval', 'beta_interval',
                   'source_prefix', 'precision', 'residual_intervals', 'cold_reason']},
    'GEOMETRY': {
        'key': ['branch', 'block', 's', 'policy'],
        'fields': ['active_tickers', 'rank', 'symbolic_dependencies', 'log_norm_interval',
                   'precision', 'five_balances_ideal', 'five_balances_saved',
                   'norm_D', 'norm_U', 'cosine_D_U', 'sign_changes', 'zero_direction']},
    'EVAL_LEDGER': {
        'key': ['profile_id', 'measure_id', 'kind', 'policy', 'comparison'],
        'fields': ['status', 'attempts', 'repeat', 'support', 'missing_reasons', 'opened_at'],
        'stage': 'E only, not materialized in M1'},
    'POSTHOC_MASK_CONTROL': {
        'key': ['branch', 'block', 's', 'policy', 'measure_id'],
        'fields': ['original_weights', 'positive_support', 'operator_norm_interval',
                   'reprojected_delta_interval', 'saved_balance'],
        'stage': 'E only, not materialized in M1'}}
