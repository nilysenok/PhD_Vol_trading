"""841 target-free process generator; caller owns the source capability."""
from hashlib import sha256
import numpy as np
import pandas as pd
from . import options_native841 as native, options_problem841 as problem
from .options_cohort841 import flatten, references, transforms
from .own_lj_io import packet


def blocks(year):
    if year not in (2016, 2018): raise ValueError('841_DEV_ENDPOINT_ONLY')
    return list(pd.period_range('2015Q1', f'{year-1}Q4', freq='Q'))+[pd.Period(str(year), freq='Y')]


def replay(frame, tag, year, lineage, permit, cache):
    if {'full': 2016, 'T2019': 2018}.get(tag) != year:
        raise ValueError('841_BRANCH_ENDPOINT')
    if tuple(sorted(frame.ticker.unique())) != native.NAMES:
        raise ValueError('841_FIXED17_SOURCE')
    axis, parents, ledger_sha = native.own_anchors(tag, lineage)
    for block in blocks(year):
        cut, end = np.datetime64(block.start_time, 'D'), np.datetime64(block.end_time, 'D')
        civil = np.arange(cut, end+np.timedelta64(1, 'D'), dtype='datetime64[D]')
        archives = [native.native(lineage, f'{tag}_{block}_{h}') for h in native.H]
        kge, at = native.civil_kge(frame, archives, civil)
        train = cache.table(archives[0]['train_s']); source = cache.table(civil)
        anchor_at = axis.searchsorted(civil)
        np.testing.assert_array_equal(axis[anchor_at], civil)
        for hi, h in enumerate(native.H):
            old = archives[hi]; key = f'{tag}_{block}_{h}'
            parent = parents[hi, anchor_at]
            np.testing.assert_array_equal(parent[at], old['query_LJ'])
            if not np.isfinite(parent).all() or not (parent > 0).all():
                raise ValueError('841_POSITIVE_AS_ISSUED_PARENT')
            spec = problem.prepare(old['train_s'], old['train_v'], old['train_i'], old['train_z'],
                old['train_pathvalid'], train['known'], train['date'], train['ratio'],
                train['coordinates'], train['c'], cut)
            cc, level, u = transforms(spec, source)
            legacy = kge['pathvalid'] & kge['raw_ok'] & old['legacy_active']
            support = problem.query_support(spec, u[at], source['known'][at],
                kge['pathvalid'][at], legacy[at], kge['query_z'][at], parent[at])
            civil_support = problem.query_support(spec, u, source['known'], kge['pathvalid'],
                legacy, kge['query_z'], parent)
            spec['potential'] = support['potential']
            keys, rows = references(tag, h, old['train_s'], old['train_i'],
                old['train_v'], old['train_LJ'], lineage)
            out = dict(tag=np.array(tag), block=np.array(str(block)), h=np.array(h), names=np.array(native.NAMES),
                cut=np.array(cut), end=np.array(end), s=old['query_s'], civil_s=civil,
                query_civil_index=at, train_key=keys, train_row=rows,
                query_z=kge['query_z'][at], civil_z=kge['query_z'],
                query_LJ=parent[at], civil_LJ=parent, query_legacy_valid=legacy[at], civil_legacy_valid=legacy,
                query_pathvalid=kge['pathvalid'][at], civil_pathvalid=kge['pathvalid'],
                query_C=cc[at], query_level=level[at], query_u=u[at], civil_C=cc, civil_level=level, civil_u=u,
                source_native_sha=old['source_native_sha'], source_parent_sha=old['source_parent_sha'],
                source_private_active_sha=np.array(lineage['records'][key]['legacy_private_active']['sha256']),
                source_api_grant_sha=np.array(permit['source_api_grant_sha256']),
                source_lineage_sha=np.array(permit['lineage_manifest_sha256']), source_ledger_sha=np.array(ledger_sha))
            out.update({k: old[k] for k in ('train_s', 'train_v', 'train_i', 'train_z', 'train_LJ', 'train_pathvalid')})
            out.update(flatten(spec)); out.update(support)
            out.update({'civil_'+k.removeprefix('query_'): v for k, v in civil_support.items() if k != 'potential'})
            for label, table in (('train', train), ('civil', source), ('query', {k: v[at] for k, v in source.items()})):
                out.update({label+'_source_'+k: v for k, v in table.items()})
            past_parameters = {k: v for k, v in flatten(spec).items() if k != 'potential'}
            out['parameter_sha'] = np.array(sha256(packet(past_parameters)).hexdigest())
            yield key, out
