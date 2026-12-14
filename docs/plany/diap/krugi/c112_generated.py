"""Synthetic C112 integration with actual public control engine, no market reader."""
import sys
import pandas as pd
from c104_provenance import target_snapshot, selected_digest
from c112_provenance import ROOT
from c112_spec import SOURCE_FIELDS
from c112_independent_fixtures import markets as generate


def enrich(market):
    folder = str(ROOT/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import c_dannye as data
    bars = pd.concat([x.assign(ticker=t) for t, x in market['bary'].items()], ignore_index=True)
    daily = pd.Series(100., index=market['dni'])
    standard = data.sobrat_rynok(bars, daily, market['stavka'], 'M10', 'razrabotka',
        pd.Timestamp('2021-12-30'), indeks=pd.Series(100., index=market['setka']))
    standard.update({k: v for k, v in market.items() if k.startswith('c105_')})
    return standard


def markets(cash=False, sparse=False):
    full, standard, original, sources = generate(cash=cash, sparse=sparse)
    return full, enrich(standard), enrich(original), sources


def synthetic_provenance(full):
    raw = {t: b[[k for k in SOURCE_FIELDS if k in b]] for t, b in full['bary'].items()}
    return dict(round='C112', synthetic=True, candidate_raw_digest=selected_digest(raw),
                target_csv=target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv'))
