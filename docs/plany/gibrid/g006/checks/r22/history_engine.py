"""Independent causal R22-S replay; no evaluation or loss calculation."""
from pathlib import Path
from datetime import date, timedelta
from fractions import Fraction as F
import hashlib
import math
import sys
import time
import resource
import state
import fit
import policies
from history_streams import Streams, canonical
from history_expressions import MarketExpression, CoarseModel, Loadings
from history_menu import menu as issue_real, enable_pure_projection_cache

HERE = Path(__file__).resolve().parent
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
class CausalReplay:
    def __init__(self, output, branch, source, blocks):
        self.branch, self.source, self.blocks = branch, source, blocks
        self.start, self.stop = date(2015, 1, 1), blocks[-1][2]
        self.current_stop = blocks[0][2]
        self.output = Streams(output)
        self.prices = {n: state.Prices(n) for n in NAMES}
        self.archives = {n: state.ErrorArchive() for n in NAMES}
        self.market = {n: [] for n in NAMES}
        self.pending = {n: {} for n in NAMES}
        self.train = {n: [] for n in NAMES}
        self.sealed = set()
        self.load_cache = {}
        self.fit_cache = {}
        self.model_cache = {}
        self.param_written = set()
        self.block_counts = {b: dict(issuance=0, labels=0, signal_updates=0, training_labels=0, fit_label_accesses=0, loading_label_accesses=0) for b, _c, _s in self.blocks}
        for b, _c, _s in self.blocks:
            for kind in ["issuance", "labels", "parameters", "geometry", "residuals"]:
                self.output.ensure(kind, self.branch, b)
        self.format_sha = hashlib.sha256((HERE.parents[1] / 'reserve/R22_S_FORMAT.md').read_bytes()).hexdigest()
        self.code_sha = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in [
            "history_engine.py", "history_streams.py", "history_source.py", "history_expressions.py", "history_menu.py",
            "state.py", "fit.py", "policies.py", "exact.py", "intervals.py"]}
        self.read_dates = []
        self.count = dict(issuance=0, labels=0, signal_updates=0, training_labels=0,
                          active_D=0, active_U=0, active_S=0, valid_positive=0, valid_zero=0, invalid=0, unresolved=0)

    def key(self, record):
        return {k: record[k] for k in ['branch', 'block', 's', 'ticker']}

    def receive(self, day, received):
        assert day < received <= self.stop
        self.read_dates.append(day)
        raw = self.source.values(day, received, self.current_stop)
        bases = {n: self.prices[n].issue(day)['B'] for n in NAMES}
        inputs = {n: v for n, v in raw.items() if state.valid(v, n, day)}
        for name in NAMES:
            m = state.donor_market(inputs, bases, name)
            if m is not None:
                self.market[name].append((day, m))
        for name in NAMES:
            if name not in raw:
                continue
            value = raw[name]
            self.prices[name].receive(day, value)
            index = len(self.prices[name].positions)
            for record in self.pending[name].pop(index, []):
                assert record['target_idx'] == index and record['s_date'] < received
                positive = math.isfinite(value) and value >= 0
                ok = positive and day < record['block_stop']
                status = 'valid_zero' if ok and value == 0 else 'valid_positive' if ok else 'invalid'
                label = dict(self.key(record), target_idx=index, v=day.isoformat(), received=received.isoformat(),
                             Y=value.hex() if math.isfinite(value) else None, R=bool(ok), P=bool(ok and value > 0), reason=status)
                self.output.write('labels', self.branch, record['block'], label)
                self.count['labels'] += 1
                self.block_counts[record['block']]['labels'] += 1
                if status in self.count:
                    self.count[status] += 1
                if ok:
                    train = {k: record[k] for k in ['B', 'X', 'errors', 'target_idx', 'block_cut', 'block_stop', 'market_expr']}
                    train.update(s=record['s_date'], v=day, received=received, Y=value, mu_old=record['mu_old'])
                    self.train[name].append(train)
                    self.count['training_labels'] += 1
                    self.block_counts[record['block']]['training_labels'] += 1
                result = self.archives[name].reveal(record['archive'], day, value,
                                                     record['block_cut'], record['block_stop'], received)
                self.count['signal_updates'] += int(result == 'ok')
                self.block_counts[record['block']]['signal_updates'] += int(result == 'ok')

    def seal(self, block):
        if block in self.sealed:
            return
        self.sealed.add(block)
        for name in NAMES:
            for index in list(self.pending[name]):
                keep = []
                for record in self.pending[name][index]:
                    if record['block'] != block:
                        keep.append(record)
                        continue
                    label = dict(self.key(record), target_idx=index, v=None, received=None, Y=None,
                                 R=False, P=False, reason='unresolved')
                    self.output.write('labels', self.branch, block, label)
                    self.count['labels'] += 1
                    self.block_counts[record['block']]['labels'] += 1
                    self.count['unresolved'] += 1
                if keep:
                    self.pending[name][index] = keep
                else:
                    del self.pending[name][index]

    def issue(self, query, block, cut, stop):
        self.last_query = query.isoformat()
        current = {n: self.prices[n].issue(query) for n in NAMES}
        errors = {n: tuple(self.archives[n].recent()) for n in NAMES}
        market = {}
        for name in NAMES:
            previous = [m for d, m in self.market[name] if d < query][-44:]
            market[name] = MarketExpression(previous[-22:], previous[:22]) if len(previous) == 44 else None
        coarse, selected_rows = {}, {}
        if cut not in self.fit_cache:
            self.fit_cache[cut] = {n: tuple(r for r in self.train[n] if r['v'] < cut and r['received'] <= cut
                and r['block_cut'] <= r['s'] < r['block_stop'] and r['block_cut'] <= r['v'] < r['block_stop']) for n in NAMES}
        if cut not in self.model_cache:
            self.model_cache[cut] = {n: CoarseModel(self.fit_cache[cut][n]) for n in NAMES}
            self.block_counts[block]['fit_label_accesses'] += sum(len(v) for v in self.fit_cache[cut].values())
        ready_fit, ready_load = True, True
        for name in NAMES:
            q = dict(current[name], errors=errors[name])
            coarse[name] = self.model_cache[cut][name].predict(q)
            ready_fit &= not coarse[name]['cold']
            selected = [r for r in self.fit_cache[cut][name] if r['market_expr'] is not None]
            supported = len({r['target_idx'] for r in selected}) >= 22
            ready_load &= supported
            selected_rows[name] = selected
        if cut not in self.load_cache:
            self.load_cache[cut] = Loadings(NAMES, selected_rows)
            self.block_counts[block]['loading_label_accesses'] += sum(len(v) for v in selected_rows.values())
        loadings = self.load_cache[cut]
        ready_d = ready_fit and all(len(errors[n]) == 22 for n in NAMES)
        ready_s = ready_fit and ready_load and all(market[n] is not None for n in NAMES)
        ready = dict(D=bool(ready_d), U=bool(ready_d), S=bool(ready_s))
        bs, xs = [[current[n][key] for n in NAMES] for key in ['B', 'X']]
        mus = [coarse[n]['mu_saved'] for n in NAMES]
        menu, certificates = issue_real(bs, xs, mus, [errors[n] for n in NAMES], [market[n] for n in NAMES], loadings, ready)
        for name in NAMES:
            snapshot = self.model_cache[cut][name].snapshot()
            load_snapshot = loadings.snapshot_name(name)
            key = (cut, name, tuple(snapshot.get('precisions', {})), tuple(load_snapshot['precisions']))
            if key not in self.param_written:
                self.param_written.add(key)
                self.output.write('parameters', self.branch, block, dict(ticker=name, cut=cut.isoformat(),
                                  coarse=snapshot, loadings=load_snapshot))
        self.count['active_D'] += int(ready_d)
        self.count['active_U'] += int(ready_d)
        self.count['active_S'] += int(ready_s)
        for name, mu, i in zip(NAMES, mus, range(17)):
            prices = current[name]
            stream = dict(branch=self.branch, block=block, s=query.isoformat(), ticker=name,
                          u=prices['u'], target_idx=prices['target_idx'], source_cut=cut.isoformat(),
                          B=prices['B'].hex(), X=prices['X'].hex(), mu_old=mu.hex(),
                          ready_D=bool(ready_d), ready_U=bool(ready_d), ready_S=bool(ready_s),
                          pi={p: menu[p][i].hex() for p in policies.MENU})
            assert not {'v', 'Y', 'R', 'P'} & set(stream)
            self.output.write('issuance', self.branch, block, stream)
            self.count['issuance'] += 1
            self.block_counts[block]['issuance'] += 1
            archive = self.archives[name].issue(self.branch, block, name, query, prices, mu)
            record = dict(stream, B=prices['B'], X=prices['X'], mu_old=mu, errors=errors[name],
                          s_date=query, block_cut=cut, block_stop=stop, archive=archive)
            record['market_expr'] = market[name]
            self.pending[name].setdefault(prices['target_idx'], []).append(record)
        for policy, certificate in certificates.items():
            payload = canonical(certificate)
            self.output.write('geometry', self.branch, block, dict(s=query.isoformat(), policy=policy,
                              rank=certificate['rank'], precision=certificate['dps'], sha256=hashlib.sha256(payload).hexdigest()))
            self.output.write('residuals', self.branch, block, dict(s=query.isoformat(), policy=policy,
                              ideal=certificate.get('ideal_ratio'), saved=certificate.get('saved_ratio'),
                              complement=certificate.get('complement_saved_ratio')))

    def run(self):
        began = time.monotonic()
        enable_pure_projection_cache()
        day = date(2014, 1, 1)
        while day < self.start:
            self.receive(day, day + timedelta(days=1))
            day += timedelta(days=1)
        query = self.start
        while query <= self.stop:
            if query != self.start:
                self.receive(query - timedelta(days=1), query)
            for block, cut, stop in self.blocks:
                if query == stop:
                    self.seal(block)
                    self.output.close_block(self.branch, block)
                    self.output.checkpoint(self.branch, block, dict(cut=cut.isoformat(), stop=stop.isoformat(),
                        counts=self.block_counts[block], code_sha256=self.code_sha, evaluations=0))
            if query == self.stop:
                break
            block, cut, stop = next(b for b in self.blocks if b[1] <= query < b[2])
            self.current_stop = stop
            self.issue(query, block, cut, stop)
            query += timedelta(days=1)
        for block, _cut, _stop in self.blocks:
            self.seal(block)
        metadata = dict(status='R22_SYNTHETIC_ENGINE' if getattr(self.source, 'artificial', False) else 'R22_HISTORICAL_S_ONLY', count=self.count, first=self.start.isoformat(), stop=self.stop.isoformat(),
                        read_first=min(self.read_dates).isoformat(), read_last=max(self.read_dates).isoformat(),
                        reads=len(self.read_dates), elapsed_seconds=time.monotonic() - began,
                        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, block_counts=self.block_counts,
                        actual_history_reads=0 if getattr(self.source, 'artificial', False) else len(self.source.receipts), evaluations=0, code_sha256=self.code_sha, format_contract_sha256=self.format_sha,
                        block_boundaries={b: dict(cut=c.isoformat(), stop=s.isoformat()) for b, c, s in self.blocks})
        result = self.output.close(metadata)
        print(f"S complete: {self.count}; seconds={result['elapsed_seconds']:.3f}")
        return result

