"""Generate role-specific input witnesses and a separate C118 serialization oracle."""
from dataclasses import replace
import importlib

from r05_adapter import assemble, fingerprints, require
from r05_replay import TEMP, sha
from r05_rate_fixture import candidate, aux, make_prices
from r05_synthetic import fixture
from wave05_store import REF
from capital05_panel import panel
from s502.artificial import matrix

from c118_store import RunStore
from c131_generated import _descriptors


def generate(root, role, mode):
    require(mode in ('positive','cash','matrix') and TEMP in root.parents and root.name=='generated',
            'generated inputs only')
    oracle = root/role
    seed = candidate()
    chosen = replace(panel() if mode=="positive" else matrix() if mode=="matrix" else fixture(mode), rate_base_nominal=seed.rate_base_nominal,
                     raw_calendar=seed.raw_calendar)
    make_prices(oracle/'M10',chosen)
    pins = aux(oracle/'1734',chosen)
    views = assemble(chosen)
    prov = dict(fingerprints(views), role=role, round='C118', synthetic=True,
                control_descriptors=_descriptors())
    module = importlib.import_module('c118_'+('independent_' if role=='independent' else '')+'pipeline')
    store = RunStore(oracle/'writer',prov)
    reference = store.evaluate(REF,'S5',lambda:module.central_result(views[0],REF,years=range(2015,2022)),
                               scorer=lambda value:module.score_result(value,'S5'))
    store.finish({REF:reference['views']['primary']['metrics']})
    # The mock historical archive has metadata only. Originals stay with the fixture writer.
    old = oracle/'C118'
    for name in ['provenance.json','lifecycle.jsonl']:
        target = old/name
        target.parent.mkdir(exist_ok=True,parents=True)
        with target.open('xb') as f:
            f.write((oracle/'writer'/name).read_bytes())
    folder = 'id_'+REF.encode().hex()+'_'+reference['attempt_id']
    (old/folder).mkdir()
    for name in ['manifest.json','START.json']:
        with (old/folder/name).open('xb') as f:
            f.write((oracle/'writer'/folder/name).read_bytes())
    return dict(pins1734=pins, pins118=[sha(old/name) for name in ('provenance.json','lifecycle.jsonl')])
