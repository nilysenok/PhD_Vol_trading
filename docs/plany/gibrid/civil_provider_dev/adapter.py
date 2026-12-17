"""Executable civil DEV backbone; imports/readers remain behind the purpose permit."""
from datetime import date, datetime, time, timedelta
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from guard import DOC, ROOT, require


def assert_teacher_keys(accepted, history, before, names, tag):
    generic = {(row.key, str(row.target_day)) for row in accepted}
    native = set()
    for h, entries in history.items():
        for entry in entries[before[h]:]:
            for s, v, i in zip(entry[0], entry[1], entry[2]):
                native.add(((tag, str(s), names[int(i)], h), str(v)))
    if generic != native:
        raise ValueError('generic positive-origin teacher19 keys differ from native bank')
    return sorted(generic)


def runtime(permit):
    require(permit)  # Must precede all scientific/model/source imports.
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    from models_v2.gl3v.gibrid import own_lj_core as old
    from models_v2.gl3v.gibrid.own_lj_prod_model import FrozenLJ
    from models_v2.gl3v.gibrid.own_lj_prod_bank import TeacherBank, digest
    engine = ROOT / 'docs/plany/gibrid/source_closed_forward_origin/civil_provider'
    sys.path.insert(0, str(engine))
    from engine_provider import CivilProvider, BarReceipt
    from engine_ledger import MOSCOW, canonical, morning
    from engine_teachers import TeacherMaterializer, TargetReceipt
    return dict(np=np, pd=pd, old=old, Model=FrozenLJ, Bank=TeacherBank, digest=digest,
                Provider=CivilProvider, Receipt=BarReceipt, canonical=canonical,
                Moscow=MOSCOW, morning=morning, Materializer=TeacherMaterializer, Target=TargetReceipt)


def replay(frame, tag, year, api, emit, emit_issue=None):
    """Primary from raw frame only. emit receives finished original-grid block arrays."""
    np, pd, old = api['np'], api['pd'], api['old']
    if {'full': 2016, 'T2019': 2018}.get(tag) != year:
        raise ValueError('DEV endpoints only')
    names = tuple(sorted(frame.ticker.unique()))
    if len(names) != 17:
        raise ValueError('17-name source required')
    start, stop = date(2015, 1, 1), date(year, 12, 31)
    provider, bank = api['Provider'](tag, names, start, stop), api['Bank'](tag, names)
    records, raw_index = [], {}
    for row in frame.itertuples(index=False):
        d = pd.Timestamp(row.date).date()
        body = sha256(api['canonical']((str(d), row.ticker, float(row.rv).hex(), float(row.jump).hex()))).hexdigest()
        stamp = datetime.combine(d, time.max, api['Moscow'])
        receipt = api['Receipt'](d, row.ticker, float(row.rv), 'S01_DATE_PREFIX_SIMULATED_V1', body, stamp)
        records.append(receipt); raw_index[d, row.ticker] = (float(row.jump), body)
    records.sort(key=lambda r: (r.available_from, r.name))
    position, current, model, active = 0, None, None, {}
    block_meta, generic_rows, journal = {}, [], []
    prefix_hash, parameter_hash = '', ''

    def prefix():
        nonlocal prefix_hash
        view = provider.view(day)
        prefix_hash = sha256(api['canonical']([r.body_sha256 for r in view])).hexdigest()
        rows = []
        for r in view:
            jump, expected = raw_index[r.day, r.name]
            if expected != r.body_sha256:
                raise ValueError('raw receipt body binding')
            rows.append((r.name, pd.Timestamp(r.day), r.value, jump))
        return pd.DataFrame(rows, columns=['ticker', 'date', 'rv', 'jump'])

    def begin(block):
        nonlocal model, active, parameter_hash
        cut = np.datetime64(block.start_time, 'D')
        model = api['Model'](tag, prefix(), bank, cut)
        provenance = {'cut': np.array(cut), 'state': model.state.parameters}
        for h in old.H:
            if model.level[h] is not None:
                ids, center, coefs = model.level[h]
                provenance.update({f'L{h}_ids': ids, f'L{h}_center': center})
                provenance.update({f'L{h}_{key}': beta for key, beta in coefs.items()})
            if model.contrast[h] is not None:
                for key, value in zip(('ids', 'center', 'scale', 'beta'), model.contrast[h]):
                    provenance[f'J{h}_{key}'] = value
        parameter_hash = api['digest'](provenance)
        active = {h: [] for h in old.H}
        meta = {}
        for h in old.H:
            arrays = {}
            old.merged(bank.history16[h], 'bank16', arrays)
            old.merged(bank.history19[h], 'bank19', arrays)
            for label, history, heads in (('bank16', bank.history16[h], ('XP', 'O', 'T0', 'R')),
                                           ('bank19', bank.history19[h], ('T0',))):
                den, source = [], []
                for entry in history:
                    for s, i in zip(entry[0], entry[2]):
                        issued, _ = bank.issues[h, str(s)]
                        den.append([issued[k][0, i] for k in heads]); source.append(str(pd.Period(pd.Timestamp(s), freq='Q')))
                values = np.asarray(den, float).reshape(-1, len(heads))
                arrays[label + '_denominator'] = values
                arrays[label + '_sourceblock'] = np.asarray(source, dtype='U8')
                arrays[label + '_denominator_sha256'] = np.array(sha256(np.ascontiguousarray(values, dtype='<f8').tobytes()).hexdigest())
            _, r16, ready16 = old.level.eligible(bank.history16[h], cut)
            _, r19, ready19 = old.contrast.eligible(bank.history19[h], cut)
            old.export_fit('fit16', r16, ready16, arrays); old.export_fit('fit19', r19, ready19, arrays)
            arrays['state_parameters'] = model.state.parameters.copy()
            ids = arrays['bank19_i']; count = np.bincount(ids, minlength=17)
            arrays['bank19_weight'] = 1. / (17 * count[ids]) if len(ids) else np.empty(0)
            meta[h] = arrays
        block_meta[str(block)] = meta

    def finish(block):
        # Evaluation index is selected only after every civil issue in this block.
        scope = frame[(frame.date >= block.start_time) & (frame.date <= block.end_time)]
        old_axis = np.sort(scope.date.unique()).astype('datetime64[D]')
        for h in old.H:
            packets = active[h]
            s = np.concatenate([a['s'] for a in packets]); use = np.isin(s, old_axis)
            arrays = dict(block_meta[str(block)][h])
            keys = ('B', 'XP', 'O', 'R', 'T0', 'L_J', 'z16', 'z19', 'ready16', 'ready19')
            arrays.update({key: np.concatenate([a[key] for a in packets])[use] for key in keys})
            arrays['state_at_query'] = np.concatenate([a['state_at_query'] for a in packets])[use]
            arrays.update(tag=np.array(tag), block=np.array(str(block)), h=np.array(h),
                          cut=np.array(np.datetime64(block.start_time, 'D')), end=np.array(np.datetime64(block.end_time, 'D')),
                          names=np.array(names), s=s[use], availability_kind=np.array('SIMULATED_REPLAY_CONTRACT'))
            # Original label/mask semantics, after issue; not used for selecting requests.
            panel = frame[frame.date <= block.end_time]
            y, v = old.p.labels(panel, arrays['s'], list(names), h)
            arrays.update(Y=y, v=v, mask16=old.trainer.trainmask(names, y, v) & arrays['ready16'],
                          mask19=old.trainer.trainmask(names, y, v) & arrays['ready19'])
            emit(f'{tag}_{block}_{h}', arrays)

    def close_quarter(q):
        end = pd.Period(q, freq='Q').end_time
        cut_day = (end + pd.Timedelta(days=1)).normalize().date()
        cut = datetime.combine(cut_day, time.min, api['Moscow'])
        panel = frame[frame.date <= end]
        receipts, targets, bindings = {}, [], set()
        source_receipts = provider.snapshot_receipts()
        request_index = {(issue.request.origin, issue.request.name, issue.request.h): issue.request
                         for issue in provider.ledger.entries().values()}
        for key, (issued, _) in bank.issues.items():
            h, s = key
            if str(pd.Period(pd.Timestamp(s), freq='Q')) != q:
                continue
            y, v = old.p.labels(panel, issued['s'], list(names), h)
            received = np.full(y.shape, np.datetime64('NaT', 'D'))
            good = ~np.isnat(v); received[good] = v[good]
            receipts[key] = dict(Y=y, v=v, received_at=received)
            for i, name in enumerate(names):
                origin = pd.Timestamp(s).date()
                if not issued['ready19'][0, i] or (origin, name) not in source_receipts or np.isnat(v[0, i]):
                    continue
                target_day = pd.Timestamp(v[0, i]).date()
                target = source_receipts[target_day, name]
                request = request_index[origin, name, h]
                bindings.add((request.key, target_day.isoformat()))
                targets.append((request, target_day, target))
        clock = sha256(api['canonical'](('SIMULATED_DEV_LABEL_CLOCK', tag, q, sorted(bindings)))).hexdigest()
        materializer = api['Materializer'](provider, {clock: bindings})
        packets = [api['Target'](r, d, bar.body_sha256, clock, bar.available_from) for r, d, bar in targets]
        accepted = materializer.close((int(q[:4]), int(q[-1])), cut, packets)
        generic_rows.extend(accepted)
        before = {h: len(bank.history19[h]) for h in old.H}
        bank.close_quarter(q, receipts, np.datetime64(cut_day, 'D'))
        audited_keys = assert_teacher_keys(accepted, bank.history19, before, names, tag)
        journal.append(dict(quarter=q, cut=str(cut_day), generic_rows=len(accepted),
                            teacher19_keys_sha256=sha256(api['canonical'](audited_keys)).hexdigest(),
                            origin_rule='POSITIVE_RECEIPT_ONLY', availability_kind='SIMULATED_REPLAY_CONTRACT'))

    day = start
    while day <= stop:
        arrivals = []
        while position < len(records) and records[position].available_from < api['morning'](day):
            arrivals.append(records[position]); position += 1
        requests = provider.open_day(day, arrivals)
        block = pd.Period(str(day), freq='Q') if day.year < year else pd.Period(str(year), freq='Y')
        if current is None or block != current:
            if current is not None:
                finish(current)
                close_quarter(str(current))  # Only warm quarters; outer year is never appended.
            current = block; begin(block)
        issued = model.issue(prefix(), np.datetime64(day, 'D'), str(block))
        request_map = {(r.name, r.h): r for r in requests}
        for packet in issued:
            packet['state_at_query'] = model.state.state[:, :, 0].copy()[None, :, :]
            bank.record({k: v for k, v in packet.items() if k != 'state_at_query'})
            h = int(packet['h']); active[h].append(packet)
            hashes = dict(feature=api['digest']({k: packet[k] for k in ('z16', 'z19', 'ready16', 'ready19')}),
                          state=api['digest']({'state': packet['state_at_query'], 'parameters': model.state.parameters}),
                          source=prefix_hash, parameter=parameter_hash)
            for i, name in enumerate(names):
                sealed = provider.seal(request_map[name, h], float(packet['L_J'][0, i]), hashes, bool(packet['ready19'][0, i]))
                if emit_issue is not None:
                    emit_issue(api['canonical'](asdict(sealed)) + b'\n')
        day += timedelta(days=1)
    finish(current)
    return dict(branch=tag, endpoint=str(stop), keys=3 * len(old.blocks(year)),
                request_count=len(provider.ledger.entries()), issue_ledger_sha256=provider.ledger.digest(),
                warm_quarters=journal, metrics_computed=0, extra_civil_metrics_computed=0,
                oracle_as_input=False, availability_kind='SIMULATED_REPLAY_CONTRACT')
