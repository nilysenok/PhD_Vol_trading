"""Chronological S contour. Procedural synthetic source only; no E imports."""
from datetime import date, timedelta
from real import real, certify_equations
from model import Prices, phi, error, fit_coarse, market_window, donor_mean, slope
from fit_cache_top import coarse_mu_cached as coarse_mu
from choices_cached import choices
from prefix_cache import FrozenPrefix
from real import mean
from s_digest import digest, expressions
from history_sink import HistoricalSink as Sink
from adapter import PrefixSource


def block_at(day, branch):
    outer = 2016 if branch == 'E2016' else 2018 if branch == 'E2018' else None
    if outer is None or day.year < 2015 or day.year > outer:
        raise ValueError('branch calendar')
    if day.year == outer:
        return str(outer), date(outer, 1, 1), date(outer+1, 1, 1)
    q = (day.month-1)//3+1
    cut = date(day.year, 3*q-2, 1)
    stop = date(day.year+1, 1, 1) if q == 4 else date(day.year, 3*q+1, 1)
    return f'{day.year}Q{q}', cut, stop


class HistoricalFlow:
    def __init__(self, source, branch='E2016', sink=None):
        if type(source) is not PrefixSource or source.kind != 'R22_APPROVED_PREFIX_SOURCE':
            raise PermissionError('own admitted prefix adapter required')
        if source.mode == 'history' and (sink is None or sink.mode != 'history'):
            raise PermissionError('explicit historical sink required')
        self.source, self.branch, self.sink = source, branch, sink or Sink(mode='fixture')
        self.names = source.names
        if len(self.names) != 17 or tuple(sorted(self.names)) != self.names:
            raise ValueError('17 ordered names')
        self.states = {n: Prices() for n in self.names}
        self.pending, self.completed, self.representatives = {}, [], set()
        self.archives = {n: [] for n in self.names}
        self.markets = {n: [] for n in self.names}
        self.first_day, self.block = date(2014, 1, 1), None
        self.last_received = self.first_day-timedelta(days=1)
        self.counts = dict(source_calls=0, issued=0, target_label_receipts=0,
                           source_rows_read=0, target_Y_unique=0, e_updates=0,
                           signal_error_references=0, coarse_label_references=0,
                           market_label_references=0, first_target_label_receipt=None)

    def receive(self, day, asof):
        observations = self.source.receive(day, asof)
        self.counts['source_calls'] += 1
        self.counts['source_rows_read'] += len(observations)
        previous_B = {n: self.states[n].issue(day)['B'] for n in self.names}
        raw = dict(observations)
        if len(raw) != len(observations) or not set(raw) <= set(self.names):
            raise ValueError('source duplicate/unknown name')
        for ticker, value in observations:
            target_idx = len(self.states[ticker].positions)+1
            requests = self.pending.pop((ticker, target_idx), [])
            self.counts['target_Y_unique'] += bool(requests)
            for r in requests:
                valid = value >= 0 and r['block_cut'] <= day < r['block_stop']
                r.update(tp=day, received=asof, Y=value, valid=valid)
                self.label(r, day, asof, value, valid, 'valid_positive' if value > 0 else 'valid_zero')
                if valid:
                    self.completed.append(r)
                    if r['is_rep']:
                        r['e_value'] = error(r['B'], r['X'], value)
                        self.archives[ticker].append(r)
                        self.counts['e_updates'] += 1
            self.states[ticker].receive(day, value, ticker)
        donors = [(n, v, previous_B[n]) for n, v in observations
                  if not (n == 'IRAO' and day == date(2015, 1, 20))]
        for ticker in self.names:
            m = donor_mean(ticker, donors)
            if m['ready']:
                self.markets[ticker].append(dict(date=day, M=m['M'], donors=m['donors']))
        self.last_received = day

    def label(self, r, target_date, received, value, valid, status):
        self.counts['target_label_receipts'] += 1
        if self.counts['first_target_label_receipt'] is None:
            self.counts['first_target_label_receipt'] = received.isoformat()
        out = {k: r[k] for k in ('branch', 'block', 's', 'ticker', 'target_idx')}
        out['s'] = out['s'].isoformat()
        out.update(v=target_date.isoformat(), received=received.isoformat(), Y=float(value).hex(),
                   R=bool(valid), P=bool(valid and value > 0), status=status if valid else 'invalid',
                   reason=status if valid else 'outside_source_block')
        self.sink.emit('labels', self.branch, r['block'], out)

    def close_pending(self, block, reason):
        for key, records in list(self.pending.items()):
            keep = []
            for r in records:
                if r['block'] != block:
                    keep.append(r)
                    continue
                out = {k: r[k] for k in ('branch', 'block', 's', 'ticker', 'target_idx')}
                out['s'] = out['s'].isoformat()
                out.update(v=None, received=None, Y=None, R=False, P=False,
                           status='unresolved', reason=reason)
                self.sink.emit('labels', self.branch, block, out)
            if keep: self.pending[key] = keep
            else: del self.pending[key]

    def fit(self, block, cut, stop):
        rows = [r for r in self.completed if r['tp'] < cut and r['received'] <= cut
                and r['block_stop'] <= cut]
        rows.sort(key=lambda r: (r['s'], r['ticker']))
        self.coarse, self.loads = {}, {}
        for ticker in self.names:
            selected = [r for r in rows if r['ticker'] == ticker]
            inputs = [dict(target=r['target_idx'], phi=r['phi'], q=real(r['Y'])/real(r['B']))
                      for r in selected]
            self.counts['coarse_label_references'] += len(inputs)
            fit = fit_coarse(inputs)
            self.coarse[ticker] = fit
            source = [dict(target=r['target_idx'], Y=r['Y'], mu_old=r['mu_old'], **r['T'])
                      for r in selected if r['T']['ready']]
            self.counts['market_label_references'] += 3*len(source)
            self.loads[ticker] = {k: slope(source, k) for k in ('S', 'M', 'F')}
            report = dict(branch=self.branch, block=block, cut=cut.isoformat(),
                          stop=stop.isoformat(), ticker=ticker, ready=fit['ready'],
                          training_rows=len(inputs), distinct=len({r['target'] for r in inputs}),
                          last_tp=max((r['tp'].isoformat() for r in selected), default=None),
                          recipe=self.source.recipe)
            if fit['ready']:
                report['coefficient_sha256'] = expressions(fit['beta']+fit['center']+[fit['qbar']])
                report['equation_certificate'] = certify_equations(fit['matrix'], fit['beta'], fit['rhs'])
            self.sink.emit('parameters', self.branch, block, report)

        roots = []
        for ticker in self.names:
            for k in ('S', 'M', 'F'):
                fit = self.loads[ticker][k]
                if fit['ready']: roots.extend([fit['beta'], fit['center']])
        if all(self.loads[n]['S']['ready'] for n in self.names):
            roots.append(mean(self.loads[n]['S']['beta'] for n in self.names))
        self.frozen_prefix = FrozenPrefix(roots)

    def issue(self, day):
        block, cut, stop = block_at(day, self.branch)
        if block != self.block:
            if self.block is not None:
                self.close_pending(self.block, 'block_end_without_target')
                self.sink.close_block(self.branch, self.block, self.last_received, self.counts)
            self.sink.start_block(self.branch, block, cut, stop, self.counts)
            self.fit(block, cut, stop)
            self.block = block
        snapshots, errors, signals = {}, {}, {}
        for ticker in self.names:
            archive = [r for r in self.archives[ticker] if r['received'] <= day and r['tp'] < day
                       and r['block_cut'] <= r['s'] < r['block_stop']
                       and r['block_cut'] <= r['tp'] < r['block_stop'] and r['valid']]
            archive.sort(key=lambda r: (r['received'], r['target_idx'], r['block'], r['s']))
            errors[ticker] = [r['e_value'] for r in archive[-22:]]
            self.counts['signal_error_references'] += len(errors[ticker])
            p = self.states[ticker].issue(day)
            p['phi'] = phi(p['B'], p['X'], errors[ticker])
            p['mu_old'], proof = coarse_mu(p['B'], p['phi'], self.coarse[ticker])
            p['mu_proof'] = proof
            snapshots[ticker] = p
            signals[ticker] = market_window(self.markets[ticker], day)
        pi, ready, residuals, geo = choices(self.names, snapshots, errors, signals, self.coarse, self.loads, prefix=self.frozen_prefix)
        for i, ticker in enumerate(self.names):
            p = snapshots[ticker]
            key = (block, ticker, p['target_idx'])
            private = dict(branch=self.branch, block=block, block_cut=cut, block_stop=stop,
                           s=day, ticker=ticker, target_idx=p['target_idx'], B=p['B'], X=p['X'],
                           mu_old=p['mu_old'], phi=p['phi'], T=signals[ticker], is_rep=key not in self.representatives)
            self.representatives.add(key)
            self.pending.setdefault((ticker, p['target_idx']), []).append(private)
            out = dict(branch=self.branch, block=block, s=day.isoformat(), ticker=ticker,
                       u=p['u'], target_idx=p['target_idx'], source_cut=self.last_received.isoformat(),
                       B=p['B'].hex(), X=p['X'].hex(), mu_old=p['mu_old'].hex(),
                       ready_D=ready['D'], ready_U=ready['U'], ready_S=ready['S'],
                       pi={rule: values[i].hex() for rule, values in pi.items()})
            self.sink.emit('issuance', self.branch, block, out)
            self.counts['issued'] += 1
        for r in residuals:
            self.sink.emit('residuals', self.branch, block, dict(branch=self.branch, block=block, s=day.isoformat(), **r))
        self.sink.emit('geometry', self.branch, block, dict(branch=self.branch, block=block, s=day.isoformat(), **geo))

    def run(self, start, until):
        current = start
        while current < until:
            while self.last_received < current-timedelta(days=1):
                self.receive(self.last_received+timedelta(days=1), current)
            self.issue(current)
            current += timedelta(days=1)
        while self.last_received < until-timedelta(days=1):
            self.receive(self.last_received+timedelta(days=1), until)
        if self.block is not None:
            self.close_pending(self.block, 'branch_end_without_target')
            _, _, stop = block_at(until-timedelta(days=1), self.branch)
            self.sink.close_block(self.branch, self.block, self.last_received, self.counts,
                                  partial=until < stop)
        return self.sink.finish(dict(self.counts))
