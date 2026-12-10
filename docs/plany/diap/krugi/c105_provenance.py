"""Selected-only C105 provenance; explicit immutable C104 reuse closure."""
from pathlib import Path
from c104_provenance import provenance as generic, source_closure, sha, selected_digest

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def provenance(full, standard, original, sources, operations):
    from c105_spec import GOALS
    result = generic(full, standard, original, sources, operations,
        seeds=[BASE/'c105_reproduce.py', BASE/'c105_spec.py'])
    if result['target_csv']['values'] != GOALS:
        raise ValueError('Target CSV differs from preregistered unchanged C105 goals')
    card = ROOT/'docs/plany/diap/kartochki/C105.md'
    result['contract_sha256'][str(card.relative_to(ROOT))] = sha(card)
    for path in rate_contracts():
        result['contract_sha256'][str(path.relative_to(ROOT))] = sha(path)
    result['round'] = 'C105'
    result['preregistered_goal_values'] = GOALS
    result['rate_view'] = dict(sources['rate_view_proof'], selected_hashes={key: selected_digest(sources[key])
        for key in ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')})
    result['paper_namespace'] = 'counterfactual_gross_price; separate from actual financial book'
    return result


def rate_contracts():
    return (ROOT/'docs/plany/diap/kartochki/C105_RATE_VIEW.md', BASE/'c105_rate_actions.json',
            BASE/'key_rate_2014_2017_primary.csv')
