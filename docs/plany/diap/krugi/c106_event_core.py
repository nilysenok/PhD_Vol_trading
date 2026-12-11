"""Immutable source-event records, independent of executions and future bars."""
import pandas as pd

EVENT_COLUMNS = ('bar', 'signal_bar', 'signal_time', 'decision_time', 'bar_start', 'signal_date',
                 'source_id', 'campaign_id', 'ticker', 'name', 'parameter',
                 'mode', 'target', 'stop', 'cap', 'price_guard')


def event(ctx, bar, name, parameter, target, stop, price_guard, **fields):
    row = ctx['bars'].iloc[bar]
    identifier = name+'|'+ctx['ticker']+'|'+row.decision_time.isoformat()
    return dict(bar=int(bar), signal_bar=int(bar), signal_time=row.decision_time,
        decision_time=row.decision_time, bar_start=row.vremya,
        signal_date=row.den,
        source_id=identifier, campaign_id=identifier, ticker=ctx['ticker'],
        name=name, parameter=parameter, mode='barrier', target=float(target),
        stop=float(stop), cap=row.den+pd.Timedelta(hours=18),
        price_guard=bool(price_guard), **fields)


def finish(ctx, name, parameter, events, **aux):
    return dict(name=name, parameter=parameter, ticker=ctx['ticker'],
                events=pd.DataFrame(events) if events else pd.DataFrame(columns=EVENT_COLUMNS),
                aux={key: value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
                     for key, value in aux.items()})
