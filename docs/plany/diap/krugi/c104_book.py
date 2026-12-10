"""C104 adapters to unchanged finance and four frozen control views.

No engine import, descriptor read or history loading occurs at import.
Legacy potential events are unavailable in the public API, not inferred.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
VIEW_NAMES = ('original_unmasked_standard', 'original_cut_standard',
              'normalized_cut_standard', 'normalized_cut_fullraw')


def finance():
    folder = str(ROOT/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import c_dvizhok as E
    import c_ispolnenie as I
    return E, I


def tagged(frame, ticker):
    frame = frame.copy()
    frame.insert(0, 'ticker', ticker)
    return frame


def position_table(market, positions):
    pieces = []
    for ticker, b in market['bary'].items():
        columns = [k for k in ('vremya', 'den', 'open', 'high', 'low', 'close',
                              'volume', 'div', 'zapret_div', 'i_setki', 'i_dnya') if k in b]
        frame = b[columns].copy().reset_index(drop=True)
        frame['bar'] = np.arange(len(b))
        frame['position'] = np.asarray(positions[ticker], float)
        pieces.append(tagged(frame, ticker))
    return pd.concat(pieces, ignore_index=True)


def transition_table(market, positions):
    parts = []
    for ticker, b in market['bary'].items():
        value = np.asarray(positions[ticker], float)
        old = np.r_[0., value[:-1]]
        chosen = np.flatnonzero(value != old)
        parts.append(pd.DataFrame(dict(ticker=ticker, bar=chosen,
            timestamp=b.vremya.iloc[chosen].to_numpy(), old_x=old[chosen],
            x=value[chosen], delta_x=value[chosen]-old[chosen],
            fee=.0005*np.abs(value[chosen]-old[chosen]),
            reason='legacy_position_transition')))
    return pd.concat(parts, ignore_index=True)


def assemble(market, positions, trades=None):
    E, I = finance()
    E._plecho(market, positions)
    days = pd.concat([tagged(I.v_dni(b, positions[t]), t)
                      for t, b in market['bary'].items()], ignore_index=True)
    if trades is None:
        codes = {t: np.zeros(len(x), np.int8) for t, x in positions.items()}
        trades = I.sdelki_iz_pozicij(market['bary'], positions, codes)
    trades = trades.copy()
    trades['trade_id'] = np.arange(len(trades))
    rate = market['stavka']
    tables = dict(positions=position_table(market, positions), dni=days, trades=trades,
        rate=pd.DataFrame(dict(date=rate.index.to_numpy(), rate=rate.to_numpy())))
    tables.update(best5_tables(days, trades))
    return tables


def best5_tables(days, trades):
    """Audit the unchanged project W5 selection, without redefining trades."""
    finance()
    import c_stress as ST
    window = (pd.Timestamp('2015-01-01'), pd.Timestamp('2021-12-30'))
    ranked = ST.sdelki_v_okne(trades, window).copy()
    if 'trade_id' not in ranked:
        ranked['trade_id'] = ranked.index.to_numpy()
    ranked = ranked.sort_values(['rezultat', 'vhod', 'ticker'],
                                ascending=[False, True, True], kind='stable')
    reduced, count = ST.bez_luchshih_sdelok(days, trades, window, .05)
    ranked['rank'] = np.arange(1, len(ranked)+1)
    ranked['removed'] = ranked['rank'] <= count
    selected = ranked.head(count).copy()
    last = days.groupby('ticker').den.max()
    deduction = pd.to_datetime(selected.vyhod).dt.normalize()
    selected['deduction_day'] = deduction.where(deduction.notna(), selected.ticker.map(last))
    return dict(best5_ranking=ranked.reset_index(drop=True),
                best5_selected=selected.reset_index(drop=True), best5_reduced_days=reduced)


def book_summary(market, positions, days):
    part = days[(days.den >= pd.Timestamp('2015-01-01')) &
                (days.den <= pd.Timestamp('2021-12-30'))]
    return dict(sum_net=float(part.net.sum()/17), sum_fees=float(part.komissiya.sum()/17),
        sum_exposure=float(part.eksp.sum()/17), n_dates=int(part.den.nunique()),
        rate_index_type=type(market['stavka'].index).__name__,
        rate_index_name=market['stavka'].index.name,
        right_mark={t: dict(timestamp=str(b.vremya.iloc[-1]), close=float(b.close.iloc[-1]),
            position=float(positions[t][-1])) for t, b in market['bary'].items() if len(b)})


def auxiliary(value, prefix='aux'):
    """Preserve every publicly returned nested auxiliary, including ranks."""
    tables, metadata = {}, {}
    if isinstance(value, pd.DataFrame):
        tables[prefix] = value.reset_index()
    elif isinstance(value, pd.Series):
        tables[prefix] = pd.DataFrame(dict(index_value=value.index.to_list(),
                                           value=value.to_list()))
        metadata[prefix+'_schema'] = dict(name=value.name, index_names=value.index.names)
    elif isinstance(value, dict):
        for key, part in value.items():
            child, scalar = auxiliary(part, prefix+'_'+str(key))
            tables.update(child)
            metadata.update(scalar)
    elif isinstance(value, (list, tuple)):
        metadata[prefix+'_container'] = dict(type=type(value).__name__, length=len(value))
        for index, part in enumerate(value):
            child, scalar = auxiliary(part, prefix+'_'+str(index))
            tables.update(child)
            metadata.update(scalar)
    elif isinstance(value, np.ndarray):
        tables[prefix] = pd.DataFrame(value)
    else:
        metadata[prefix] = value
    return tables, metadata


def central_result(market, name):
    from c104_patterns import prepare
    from c104_spec import generate
    from c104_execution import simulate
    positions, parts = {}, {}
    availability = {}
    for ticker, b in market['bary'].items():
        generated = generate(b, name, context=prepare(b))
        executed = simulate(b, generated, name)
        positions[ticker] = executed['position']
        journals = dict(generated, **{k: executed[k] for k in
            ('ledger', 'campaigns', 'stops', 'decisions')})
        for key, frame in journals.items():
            parts.setdefault(key, []).append(tagged(frame, ticker))
        availability[ticker] = dict(raw_bars=len(b), events=len(generated['events']),
            executions=len(executed['ledger']), campaigns=len(executed['campaigns']))
    tables = assemble(market, positions)
    tables.update({key: pd.concat(value, ignore_index=True) for key, value in parts.items()})
    return dict(views={'primary': dict(tables=tables, market=market,
        metadata=dict(availability=availability, potential_events='complete',
                      frame_summary=book_summary(market, positions, tables['dni']),
                      book='unchanged linear poz/net, size1'))})


def engine_positions(market, result):
    return {t: result['pozicii'].loc[result['pozicii'].ticker == t, 'poz'].to_numpy()
            for t in market['bary']}


def legacy_view(market, positions, trades=None, public=None, parent_view=None):
    tables = assemble(market, positions, trades)
    tables['ledger'] = transition_table(market, positions)
    tables['events'] = pd.DataFrame(columns=['unavailable_public_E_API'])
    extra, info = auxiliary({} if public is None else public)
    tables.update(extra)
    return dict(tables=tables, market=market, metadata=dict(
        potential_events='unavailable_public_E_API',
        transition_journal='executed position changes, not potential events',
        internal_rank='unavailable_public_E_API unless among saved public auxiliary tables',
        best5_trade_convention='E_public_child_trades_reference' if trades is not None
            else 'nonzero_position_series',
        frame_summary=book_summary(market, positions, tables['dni']),
        inherited_auxiliary_from=parent_view, public_aux=info))


def control_result(full, standard, original_standard, operation):
    from c103_inputs import cut_warmup, carry_legacy
    E, _ = finance()
    original = E.poschitat(original_standard, operation, s_poziciyami=True)
    normal = E.poschitat(standard, operation, s_poziciyami=True)
    unmasked = engine_positions(original_standard, original)
    original_cut = {t: cut_warmup(x, original_standard['bary'][t].vremya)
                    for t, x in unmasked.items()}
    normal_cut = {t: cut_warmup(x, standard['bary'][t].vremya)
                  for t, x in engine_positions(standard, normal).items()}
    lifted = {t: carry_legacy(standard['bary'][t], normal_cut[t], b)
              for t, b in full['bary'].items()}
    views = {
        VIEW_NAMES[0]: legacy_view(original_standard, unmasked, original['sdelki'],
                                  original['sluzhebnoe']),
        VIEW_NAMES[1]: legacy_view(original_standard, original_cut,
                                  public=original['sluzhebnoe'], parent_view=VIEW_NAMES[0]),
        VIEW_NAMES[2]: legacy_view(standard, normal_cut, public=normal['sluzhebnoe']),
        VIEW_NAMES[3]: legacy_view(full, lifted, public=normal['sluzhebnoe'],
                                  parent_view=VIEW_NAMES[2])}
    return dict(views=views, metadata=dict(primary_view=VIEW_NAMES[3], descriptor=operation,
        internal_signals='unavailable_public_E_API; no E instrumentation'))


def score_result(result, strategy):
    from c100_reproduce import metrics
    return {name: metrics(view['market'],
                dict(dni=view['tables']['dni'], sdelki=view['tables']['trades']), strategy)
            for name, view in result['views'].items()}
