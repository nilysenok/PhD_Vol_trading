"""Sequential S fixture only: no reader for actual historical observations."""
from pathlib import Path
from datetime import date, timedelta
from fractions import Fraction as F
import argparse
import hashlib
import math
import sys
import time
import resource
import state
import fit
import policies
from s_streams import Streams, canonical
from s_arithmetic import exact_market, enable_pure_moment_cache
from s_real_menu import RealLoadings, issue_real

HERE = Path(__file__).resolve().parent
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
BLOCKS = [('2015Q1', date(2015, 1, 1), date(2015, 4, 1)),
          ('2015Q2', date(2015, 4, 1), date(2015, 7, 1))]
START, STOP = date(2015, 1, 1), date(2015, 4, 2)


def artificial(day):
    if day in {date(2015, 1, 3), date(2015, 1, 4)}:
        return {}
    result = {}
    for i, name in enumerate(NAMES):
        if name == 'MGNT' and day.toordinal() % 23 == 0:
            continue
        value = float(F(5 + (i * 3 + day.toordinal()) % 17, 2 ** 18))
        if name == 'PHOR' and day == date(2015, 2, 1):
            value = float('nan')
        if name == 'MOEX' and day == date(2015, 2, 15):
            value = 0.
        if name == 'IRAO' and day == date(2015, 1, 20):
            value = 1.
        result[name] = value
    return result


class SyntheticS:
    def __init__(self, output):
        self.output = Streams(output)
        self.prices = {n: state.Prices(n) for n in NAMES}
        self.archives = {n: state.ErrorArchive() for n in NAMES}
        self.market = {n: [] for n in NAMES}
        self.pending = {n: {} for n in NAMES}
        self.train = {n: [] for n in NAMES}
        self.sealed = set()
        self.load_cache = {}
        self.fit_cache = {}
        self.block_counts = {b: dict(issuance=0, labels=0, signal_updates=0, training_labels=0, fit_label_accesses=0) for b, _c, _s in BLOCKS}
        for b, _c, _s in BLOCKS:
            for kind in ["issuance", "labels", "parameters", "geometry", "residuals"]:
                self.output.ensure(kind, "E2016", b)
        self.format_sha = hashlib.sha256((HERE.parents[1] / 'reserve/R22_S_FORMAT.md').read_bytes()).hexdigest()
        self.code_sha = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in [
            "s_synthetic.py", "s_streams.py", "s_arithmetic.py", "s_real_menu.py",
            "state.py", "fit.py", "policies.py", "exact.py", "intervals.py"]}
        self.read_dates = []
        self.count = dict(issuance=0, labels=0, signal_updates=0, training_labels=0,
                          active_D=0, active_U=0, active_S=0, valid_positive=0, valid_zero=0, invalid=0, unresolved=0)

    def key(self, record):
        return {k: record[k] for k in ['branch', 'block', 's', 'ticker']}

    def receive(self, day, received):
        assert day < received <= STOP
        self.read_dates.append(day)
        raw = artificial(day)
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
                self.output.write('labels', 'E2016', record['block'], label)
                self.count['labels'] += 1
                self.block_counts[record['block']]['labels'] += 1
                if status in self.count:
                    self.count[status] += 1
                if ok:
                    train = {k: record[k] for k in ['B', 'X', 'errors', 'target_idx', 'block_cut', 'block_stop', 'T_S', 'T_M', 'T_F']}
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
                    self.output.write('labels', 'E2016', block, label)
                    self.count['labels'] += 1
                    self.block_counts[record['block']]['labels'] += 1
                    self.count['unresolved'] += 1
                if keep:
                    self.pending[name][index] = keep
                else:
                    del self.pending[name][index]

    def issue(self, query, block, cut, stop):
        current = {n: self.prices[n].issue(query) for n in NAMES}
        errors = {n: tuple(self.archives[n].recent()) for n in NAMES}
        market = {}
        for name in NAMES:
            previous = [m for d, m in self.market[name] if d < query][-44:]
            market[name] = exact_market(previous[-22:], previous[:22]) if len(previous) == 44 else None
        coarse, selected_rows = {}, {}
        if cut not in self.fit_cache:
            self.fit_cache[cut] = {n: tuple(r for r in self.train[n] if r['v'] < cut and r['received'] <= cut
                and r['block_cut'] <= r['s'] < r['block_stop'] and r['block_cut'] <= r['v'] < r['block_stop']) for n in NAMES}
        ready_fit, ready_load = True, True
        for name in NAMES:
            q = dict(current[name], errors=errors[name])
            coarse[name] = fit.coarse(self.fit_cache[cut][name], q, cut)
            self.block_counts[block]['fit_label_accesses'] += len(self.fit_cache[cut][name])
            ready_fit &= not coarse[name]['cold']
            selected = [r for r in self.fit_cache[cut][name] if r['T_S'] is not None]
            supported = len({r['target_idx'] for r in selected}) >= 22
            ready_load &= supported
            selected_rows[name] = selected
        if cut not in self.load_cache:
            self.load_cache[cut] = RealLoadings(NAMES, selected_rows)
        loadings = self.load_cache[cut]
        if query == cut:
            snapshot = loadings.snapshot()
            for name in NAMES:
                self.output.write('parameters', 'E2016', block, dict(ticker=name, cut=cut.isoformat(), coarse=coarse[name],
                                  loadings=snapshot[name]))
        ready_d = ready_fit and all(len(errors[n]) == 22 for n in NAMES)
        ready_s = ready_fit and ready_load and all(market[n] is not None for n in NAMES)
        ready = dict(D=bool(ready_d), U=bool(ready_d), S=bool(ready_s))
        bs, xs = [[current[n][key] for n in NAMES] for key in ['B', 'X']]
        mus = [coarse[n]['mu_saved'] for n in NAMES]
        tm = {c: [market[n]['T_' + c] if market[n] is not None else F(0) for n in NAMES] for c in ['S', 'M', 'F']}
        menu, certificates = issue_real(bs, xs, mus, [errors[n] for n in NAMES], tm, loadings, ready)
        self.count['active_D'] += int(ready_d)
        self.count['active_U'] += int(ready_d)
        self.count['active_S'] += int(ready_s)
        for name, mu, i in zip(NAMES, mus, range(17)):
            prices = current[name]
            stream = dict(branch='E2016', block=block, s=query.isoformat(), ticker=name,
                          u=prices['u'], target_idx=prices['target_idx'], source_cut=cut.isoformat(),
                          B=prices['B'].hex(), X=prices['X'].hex(), mu_old=mu.hex(),
                          ready_D=bool(ready_d), ready_U=bool(ready_d), ready_S=bool(ready_s),
                          pi={p: menu[p][i].hex() for p in policies.MENU})
            assert not {'v', 'Y', 'R', 'P'} & set(stream)
            self.output.write('issuance', 'E2016', block, stream)
            self.count['issuance'] += 1
            self.block_counts[block]['issuance'] += 1
            archive = self.archives[name].issue('E2016', block, name, query, prices, mu)
            record = dict(stream, B=prices['B'], X=prices['X'], mu_old=mu, errors=errors[name],
                          s_date=query, block_cut=cut, block_stop=stop, archive=archive)
            record.update({f'T_{c}': market[name][f'T_{c}'] if market[name] is not None else None for c in ['S', 'M', 'F']})
            self.pending[name].setdefault(prices['target_idx'], []).append(record)
        for policy, certificate in certificates.items():
            payload = canonical(certificate)
            self.output.write('geometry', 'E2016', block, dict(s=query.isoformat(), policy=policy,
                              rank=certificate['rank'], precision=certificate['dps'], sha256=hashlib.sha256(payload).hexdigest()))
            self.output.write('residuals', 'E2016', block, dict(s=query.isoformat(), policy=policy,
                              ideal=certificate.get('ideal_ratio'), saved=certificate.get('saved_ratio'),
                              complement=certificate.get('complement_saved_ratio')))

    def run(self):
        began = time.monotonic()
        enable_pure_moment_cache()
        day = date(2014, 11, 1)
        while day < START:
            self.receive(day, day + timedelta(days=1))
            day += timedelta(days=1)
        query = START
        while query <= STOP:
            if query != START:
                self.receive(query - timedelta(days=1), query)
            for block, cut, stop in BLOCKS:
                if query == stop:
                    self.seal(block)
            if query == STOP:
                break
            block, cut, stop = next(b for b in BLOCKS if b[1] <= query < b[2])
            self.issue(query, block, cut, stop)
            query += timedelta(days=1)
        for block, _cut, _stop in BLOCKS:
            self.seal(block)
        metadata = dict(status='SYNTHETIC_ONLY', count=self.count, first=START.isoformat(), stop=STOP.isoformat(),
                        read_first=min(self.read_dates).isoformat(), read_last=max(self.read_dates).isoformat(),
                        reads=len(self.read_dates), elapsed_seconds=time.monotonic() - began,
                        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, block_counts=self.block_counts,
                        actual_history_reads=0, evaluations=0, code_sha256=self.code_sha, format_contract_sha256=self.format_sha,
                        block_boundaries={b: dict(cut=c.isoformat(), stop=s.isoformat()) for b, c, s in BLOCKS})
        result = self.output.close(metadata)
        print(f"SYNTHETIC complete: {self.count}; seconds={result['elapsed_seconds']:.3f}")
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic-only', action='store_true', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    destination = Path(args.out).resolve()
    assert HERE in destination.parents
    SyntheticS(destination).run()
