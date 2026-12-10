"""Pure frozen-descriptor construction/verification; no OHLCV or market I/O."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent
DESCRIPTORS = BASE.parent/'kartochki/C100_102_unit_replay.json'
sys.path.insert(0,str(ROOT/'scripts/diap'))
from c102_provenance import dependencies

VIEW = 'NORMALIZED_REAL2015_STANDARD'
MODULES = {'C100':'c100_signals','C101':'c101_signals','C102':'c102_lifecycle'}
RULES = {
    'C100':['volume_blocks_R3','aged_R2_first_cross','prior_profile_R1_crosses_actual_entry_quota',
        'volume_weighted_median_reclaim','volume_anchor_first_cross','bull_bear_VWAP_first_cross'],
    'C101':['signed_CPR_volume_balance','accepted_static_CPR_escape','historical_CPR_migration',
        'cumulative_VWAP_support_area','prefix_volume_halves','clipped_third_moment'],
    'C102':['reversible_Pivot_inventory','volume_expiry','support_deficit_budget',
        'monotone_volume_liquidation','anchored_VWAP_turn_cycle','completed_volume_generations']}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


def accepted_controls():
    from c100_reproduce import controls
    import c_variant as V
    return {s:V.normalizovat(dict(op,razmer=1.)) for s,op in controls().items()}


def closure(seeds):
    """Include literal lazy _mod/import_module calls in legacy financial code."""
    paths = dependencies(set(seeds))
    scanned = set()
    while paths-scanned:
        path = next(iter(paths-scanned))
        scanned.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node,ast.Call) or not node.args:
                continue
            function = getattr(node.func,'id',getattr(node.func,'attr',''))
            argument = node.args[0]
            if function not in ('_mod','import_module') or not isinstance(argument,ast.Constant):
                continue
            if not isinstance(argument.value,str) or not argument.value.startswith('c_'):
                continue
            candidate = ROOT/'scripts/diap'/f'{argument.value}.py'
            if candidate.exists():
                paths |= dependencies({candidate})
    return paths


def build():
    import c_pokazateli as P
    descriptors = []
    for card,module_name in MODULES.items():
        module = importlib.import_module(module_name)
        for i,name in enumerate(module.NAMES):
            item = dict(id=f'{card}:{name}',card=card,name=name,strategy=name[:2],
                rule=RULES[card][i],parameter=module.CENTRES[name],size=1.,
                signal_module=f'docs/plany/diap/krugi/{module_name}.py',
                entrypoint='simulate' if card=='C102' else 'signals',
                formula_definition='entire pinned module and transitive local source closure',
                real_start='2015-01-01',warmup_start='2014-01-01',end='2021-12-30',
                view=VIEW,entry_gate='before execute; C102 fresh flat real-state loop',
                execution='frozen C102 fill/decide' if card=='C102' else 'c100_signals.execute',
                position_unit='linear long fraction [0,1] per ticker; portfolio divides by17',
                trade_unit='nonzero-position episode; partial fills are not separate trades',
                commission=.0005,dividend_tax_factor=.87,calendar='native D._chasy M10',
                financial_window=['2015-01-01','2021-12-30'],
                annual_contract='P.srez_goda(full P.ryad_portfelya)',
                primary=dict(sharpe_min=1.5,all_years_positive=True,
                    measure_no_worse_than_control=True,drawdown_no_worse_than_control=True,
                    without_best5_min=.7 if name.startswith('S5') else 1.))
            descriptors.append(item)
    seeds = [BASE/f'{module}.py' for module in MODULES.values()]
    seeds += [BASE/'c103_units.py',BASE/'c100_reproduce.py',ROOT/'scripts/diap/c_dvizhok.py']
    source_paths = closure(seeds)
    source_paths |= {BASE/'c103_unit_actions.json'}
    source_paths |= {P.F_CELI}
    source_paths |= {BASE.parent/f'kartochki/{c}.md' for c in MODULES}
    sources = {str(p.relative_to(ROOT)):sha(p) for p in sorted(source_paths)}
    control = accepted_controls()
    return dict(schema=1,view=VIEW,centres=descriptors,controls=control,
        controls_sha256=hashlib.sha256(encoded(control)).hexdigest(),
        goal_csv=dict(path=str(P.F_CELI.relative_to(ROOT)),sha256=sha(P.F_CELI),values=P.celi()),
        source_sha256=sources,descriptor_sha256=hashlib.sha256(encoded(descriptors)).hexdigest(),
        raw_reference=raw_references(),
        calls_per_complete_run=20,neighbours=False,selection=False)


def raw_references():
    """Only accepted JSON metadata bytes are hashed; never load price parquet."""
    paths = [ROOT/'data/run/diap_c100_author_02/result.json',
        ROOT/'data/run/diap_c101_author_01/result.json']
    paths += sorted((BASE/'c102_artifacts').glob('*.json'))
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def validate(contract):
    import c_pokazateli as P
    ids = [d['id'] for d in contract['centres']]
    expected = [f'{card}:{side}-{n}' for card in MODULES for side in ('S5','S6') for n in (1,2,3)]
    if ids!=expected or len(set(ids))!=18 or contract['calls_per_complete_run']!=20:
        raise ValueError('Expected exactly18 fixed centres and2 controls')
    if contract['view']!=VIEW:
        raise ValueError('Unexpected financial frame')
    if contract['goal_csv']['values']!=P.celi() or contract['goal_csv']['sha256']!=sha(P.F_CELI):
        raise ValueError('Frozen goals changed')
    accepted = accepted_controls()
    if contract['controls']!=accepted:
        raise ValueError('Frozen legacy control differs from accepted S5/1401,S6/355')
    if contract['controls_sha256']!=hashlib.sha256(encoded(accepted)).hexdigest():
        raise ValueError('Frozen controls digest mismatch')
    for relative,expected_sha in contract['source_sha256'].items():
        if sha(ROOT/relative)!=expected_sha:
            raise ValueError(f'Frozen source changed: {relative}')
    for relative,expected_sha in contract['raw_reference'].items():
        if sha(ROOT/relative)!=expected_sha:
            raise ValueError(f'Accepted raw reference changed: {relative}')
    actual = hashlib.sha256(encoded(contract['centres'])).hexdigest()
    if actual!=contract['descriptor_sha256']:
        raise ValueError('Frozen descriptor digest mismatch')
    for item in contract['centres']:
        module = importlib.import_module(MODULES[item['card']])
        if item['parameter']!=module.CENTRES[item['name']] or item['size']!=1.:
            raise ValueError('Fixed parameter/size changed')
    return contract


def load():
    return validate(json.loads(DESCRIPTORS.read_text()))
