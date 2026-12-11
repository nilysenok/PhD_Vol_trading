"""Selected-only C106 source/fact closure; preserves C105 rate-view policy."""
from pathlib import Path
from c104_provenance import provenance as common, source_closure, sha, selected_digest
from c106_spec import GOALS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def rate_contracts():
    return (ROOT/'docs/plany/diap/kartochki/C105_RATE_VIEW.md', BASE/'c105_rate_actions.json',
            BASE/'key_rate_2014_2017_primary.csv')


def contracts():
    return (*rate_contracts(), ROOT/'docs/plany/diap/kartochki/C106.md',
            ROOT/'docs/plany/diap/kartochki/C104.md', BASE/'c103_unit_actions.json',
            ROOT/'docs/plany/diap/celi_chestnyj.csv')


def provenance(full, standard, original, sources, operations):
    result = common(full, standard, original, sources, operations,
                    seeds=[BASE/'c106_reproduce.py', BASE/'c106_spec.py'])
    if result['target_csv']['values'] != GOALS:
        raise ValueError('C106 cannot silently change project goals')
    for path in contracts():
        result['contract_sha256'][str(path.relative_to(ROOT))] = sha(path)
    result.update(round='C106', preregistered_goal_values=GOALS,
        execution_states='fresh standalone2015 and shadow2014 on immutable source events',
        allocation_score='closed gross log-price minus shadow fees, not financial book')
    result['rate_view'] = dict(sources['rate_view_proof'], selected_hashes={key: selected_digest(sources[key])
        for key in ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')})
    return result
