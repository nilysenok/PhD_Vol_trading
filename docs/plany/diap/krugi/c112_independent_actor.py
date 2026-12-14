"""Independent close/open C112 state machine; no author actions or models."""
import numpy as np
import pandas as pd
from c112_independent_spec import definition, in_window, cap_time, domain
from c112_independent_schema import SCHEMAS, frame


class Actor:
    def __init__(self, context, generated, name, variant):
        self.bars = context['bars'].reset_index(drop=True)
        times = pd.DatetimeIndex(self.bars.vremya)
        if times.hasnans or (len(times) > 1 and (np.diff(times.asi8) < 600000000000).any()):
            raise ValueError('Raw bars overlap or have invalid order/time')
        self.ticker = context.get('ticker', 'T')
        self.strategy, self.mechanism, self.policy = definition(name, variant)
        self.variant = self.policy.split(':')[2] if len(self.policy.split(':')) == 3 else None
        self.mode = ('SHAPE', 'FULLBAR', 'RETEST')[self.mechanism-1]
        self.rows = {key: [] for key in SCHEMAS}
        self.events = generated['events'].copy(deep=True)
        if self.events['bar'].duplicated().any() or self.events.source_id.duplicated().any() or self.events.signal_date.duplicated().any():
            raise ValueError('Duplicate immutable source event')
        for event in self.events.to_dict('records'):
            index = event['bar']
            if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(times):
                raise ValueError('Source bar index is not integral/in range')
            if pd.Timestamp(event['signal_start']) != times[index] or pd.Timestamp(event['signal_time']) != times[index]+pd.Timedelta(minutes=10):
                raise ValueError('Source bar/time identity mismatch')
        self.by_bar = {int(r['bar']): r for r in self.events.to_dict('records')}
        self.x, self.state, self.active = 0., 'FLAT', None
        self.closed_day, self.cap, self.campaign = None, None, None
        self.count, self.retested, self.acceptance = 0, False, None
        self.ordinal, self.day = 0, None
        self.position = np.zeros(len(self.bars), dtype=np.float64)
        self.expired, self.expiry_reason = False, ''

    def identity(self):
        a = self.active or {}
        return dict(source_id=a.get('source_id'), policy_id=self.policy,
            source_bar=a.get('bar'), source_time=a.get('signal_time'),
            acceptance_bar=None if self.acceptance is None else self.acceptance[0],
            acceptance_time=None if self.acceptance is None else self.acceptance[1],
            mode=self.mode, variant=self.variant or 'CENTRE')

    def decision(self, i, time, phase, action, reason, **values):
        row = dict(self.identity(), bar=i, decision_time=time, phase=phase,
            action=action, reason=reason, L_star=(self.active or {}).get('L_star'))
        row.update(values)
        row['decision_id'] = f'{self.policy}|{self.ticker}|{i}|{phase}|{action}|{row["source_id"]}'
        self.rows['decisions'].append(row)

    def cancel(self, i, time, phase, reason):
        self.decision(i, time, phase, 'cancel', reason, predicate=False)
        self.state, self.active, self.acceptance = 'CANCELLED', None, None
        self.count, self.retested = 0, False
        self.expired, self.expiry_reason = True, reason

    def expire(self, i, start):
        if self.state not in ('WAIT_EXTRA', 'WAIT_RETEST', 'RETESTED'):
            return
        same = start.normalize() == pd.Timestamp(self.active['signal_date'])
        if not same or not in_window(start, self.strategy):
            self.cancel(i, start, 'open', 'wait_clock_expiry')

    def fill(self, i, start, row, target, reason):
        if not np.isfinite(float(row['open'])) or float(row['open']) <= 0:
            raise ValueError('Invalid actual fill open')
        old = self.x
        record = dict(self.identity(), ticker=self.ticker, bar=i, timestamp=start,
            old_x=old, x=target, delta_x=target-old, fee=.0005*abs(target-old),
            price=float(row['open']), reason=reason, campaign=self.ordinal,
            cap=self.cap)
        self.rows['ledger'].append(record)
        self.rows['executions'].append(dict(record))
        self.x = target
        if target == 1:
            self.campaign = dict(self.identity(), ticker=self.ticker, entry_bar=i,
                entry=start, status='open', campaign=self.ordinal, cap=self.cap)
            self.rows['campaigns'].append(self.campaign)
            self.rows['modes'].append(dict(self.identity(), ticker=self.ticker,
                entry_bar=i, entry=start, cap=self.cap))
            self.state = 'OPEN'
        else:
            self.campaign.update(exit_bar=i, exit=start, status='closed')
            self.closed_day = start.normalize()
            self.state, self.active, self.acceptance = 'DONE', None, None
            self.count, self.retested = 0, False

    def opening(self, i, row):
        start = pd.Timestamp(row['vremya'])
        if self.x and start >= self.cap:
            self.fill(i, start, row, 0., 'cap')
        if self.state == 'PENDING':
            same = start.normalize() == pd.Timestamp(self.active['signal_date'])
            minute = start.hour*60+start.minute
            ban = bool(row.get('zapret_div', False))
            blocked = self.closed_day is not None and start.normalize() <= self.closed_day
            if not same or minute >= 1080 or ban or blocked or start.year < 2015:
                reason = 'fill_guard'
                self.cancel(i, start, 'open', reason)
            elif start < self.acceptance[1]:
                raise ValueError('Execution before closed acceptance')
            else:
                self.cap = cap_time(start, self.strategy)
                self.ordinal += 1
                self.fill(i, start, row, 1., 'entry')
        self.expire(i, start)
        if self.day != start.normalize():
            if not self.x and self.state not in ('PENDING','WAIT_EXTRA','WAIT_RETEST','RETESTED'):
                self.state, self.active = 'FLAT', None
            self.day = start.normalize()
        self.position[i] = self.x

    def accept(self, i, time, reason, **values):
        self.acceptance = (i, time)
        self.rows['instructions'].append(dict(self.identity(), bar=i,
            decision_time=time, target=1., reason='entry'))
        self.state = 'PENDING'

    def source(self, i, row, time):
        event = self.by_bar[i]
        start = pd.Timestamp(row['vremya'])
        free = not self.x and (self.closed_day is None or start.normalize() > self.closed_day)
        snapshot = dict(event, policy_id=self.policy, domain_checked=False,
            window_ready=in_window(start, self.strategy), actual_free=free,
            source_status='CHECKING', source_bar=i, source_time=time, source_date=event['signal_date'], source_open=row['open'], source_high=row['high'],
            source_low=row['low'], source_close=row['close'], source_volume=row['volume'],
            frozen_level=event['L_star'], mode=self.mode, variant=self.variant or 'CENTRE')
        self.rows['source_freeze'].append(snapshot)
        domain(row, event['source_id'], i)
        snapshot['domain_checked'] = True
        ready = bool(event['admission_ready']) and bool(event['common_ready']) and in_window(start, self.strategy)
        eligible = bool(free and ready and start.year >= 2015)
        self.decision(i,time,'close','source','eligible' if eligible else 'source_guard',
            predicate=eligible, source_id=event['source_id'],source_bar=i,source_time=time,
            acceptance_bar=None,acceptance_time=None,L_star=event['L_star'])
        if not eligible:
            snapshot['source_status'] = 'BLOCKED' if not free else 'NOT_ADMITTED'
            return
        self.active, self.acceptance, self.count = dict(event), None, 0
        self.retested = self.variant == 'R0'
        snapshot['source_status'] = 'ADMITTED'
        if self.mechanism == 1:
            self.shape(i, row, time)
        elif self.mechanism == 2 and self.variant == 'K0':
            self.accept(i, time, 'K0')
        else:
            self.state = 'WAIT_EXTRA' if self.mechanism == 2 else (
                'RETESTED' if self.retested else 'WAIT_RETEST')

    def shape(self, i, row, time):
        body = float(row['close'])-float(row['open'])
        dominance = (float(row['close'])-float(row['low']))-(float(row['high'])-float(row['close']))
        accept = (body > 0 or self.variant == 'CLV_ONLY')
        accept = accept and (dominance > 0 or self.variant == 'BODY_ONLY')
        self.decision(i,time,'close','shape','accepted' if accept else 'shape_reject',
            B=body,D=dominance,predicate=bool(accept),observed_low=row['low'],observed_close=row['close'])
        if accept:
            self.accept(i,time,'SHAPE')
        else:
            self.active, self.state = None, 'REJECTED'

    def followup(self, i, row, time):
        if self.state not in ('WAIT_EXTRA', 'WAIT_RETEST', 'RETESTED'):
            return None
        start = pd.Timestamp(row['vremya'])
        if start.normalize() != pd.Timestamp(self.active['signal_date']):
            raise ValueError('Unexpired cross-date wait')
        if not in_window(start, self.strategy) or time.hour >= 18:
            self.cancel(i, time, 'close', 'followup_clock')
            return None
        domain(row, self.active['source_id'], i)
        positive = float(row['volume']) > 0
        if self.mechanism == 2:
            self.fullbar(i, row, time, positive)
        elif positive:
            self.retest(i, row, time)
        else:
            self.decision(i,time,'close','retest','v0_skip',predicate=False,observed_close=row['close'])
        return positive

    def fullbar(self, i, row, time, positive):
        held = float(row['low']) >= float(self.active['L_star'])
        values = dict(observed_low=row['low'], observed_close=row['close'], predicate=held)
        yes = bool(positive and held)
        self.decision(i,time,'close','fullbar','held' if yes else 'fullbar_cancel',
            observed_low=row['low'],observed_close=row['close'],predicate=yes)
        if not yes:
            self.state, self.active = 'CANCELLED', None
        else:
            self.count += 1
            if self.count >= (2 if self.variant == 'K2' else 1):
                self.accept(i,time,'FULLBAR')

    def retest(self, i, row, time):
        above = float(row['close']) > float(self.active['L_star'])
        values = dict(observed_close=row['close'], predicate=above)
        if self.retested:
            self.decision(i,time,'close','reclaim','accepted' if above else 'below',
                observed_close=row['close'],predicate=bool(above))
            if above:self.accept(i,time,'RECLAIM')
        else:
            self.count = 0 if above else self.count+1
            if self.count >= (2 if self.variant == 'R2' else 1):
                self.retested, self.state = True, 'RETESTED'
            self.decision(i,time,'close','retest','above' if above else 'touched',
                observed_close=row['close'],predicate=bool(not above))

    def closing(self, i, row):
        start = pd.Timestamp(row['vremya'])
        time = start+pd.Timedelta(minutes=10)
        before, followup = self.state, None
        owning = self.active
        if i in self.by_bar:
            self.source(i, row, time)
            followup = float(row['volume']) > 0
        elif self.active and i > int(self.active['bar']):
            followup = self.followup(i, row, time)
        a = self.active or {}
        expiry = pd.Timestamp(a['signal_date'])+pd.Timedelta(
            minutes=1070 if self.strategy == 'S5' else 1020) if a else pd.NaT
        self.rows['waiting'].append(dict(ticker=self.ticker, bar=i, bar_start=start,
            decision_time=time, current_date=start.normalize(), source_date=a.get('signal_date'),
            source_id=a.get('source_id'), policy_id=self.policy, state_before=before,
            state_after=self.state, followup_bar=i if followup is not None and i not in self.by_bar else None,
            positive=followup, expiry=expiry, expired=self.expired,
            expiry_reason=self.expiry_reason, count=self.count, retested=self.retested,
            pending=self.state == 'PENDING', position=self.x))
        self.rows['positions'].append(dict(ticker=self.ticker, bar=i, timestamp=start,
            position=self.x, campaign=self.ordinal if self.x else 0,
            pending_after_close=int(self.state == 'PENDING')))

    def result(self):
        tables = {name: frame(name, [dict(row,ticker=self.ticker) for row in rows]) for name, rows in self.rows.items()}
        tables['events'] = self.events.copy(deep=True)
        return dict(position=self.position.copy(), **tables)


def simulate(context, generated, centre, models=None, start_year=2015, *, variant=None):
    if models is not None or start_year != 2015:
        raise ValueError('C112 has zero models/teachers and fixed actual start2015')
    actor = Actor(context, generated, centre, variant)
    try:
        for i, row in enumerate(actor.bars.to_dict('records')):
            actor.expired, actor.expiry_reason = False, ''
            actor.opening(i, row)
            actor.closing(i, row)
    except BaseException as error:
        error.c112_partial = actor.result()
        error.c112_partial_ticker = actor.ticker
        raise
    return actor.result()
