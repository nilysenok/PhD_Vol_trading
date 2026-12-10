"""C105 toy evidence fixtures. Never loads actual market/rates or calls E."""
import importlib
import types
import numpy as np
import pandas as pd


def rate_markets(nominal):
    C = importlib.import_module('c105_inputs');R = importlib.import_module('c105_rates')
    dates = pd.date_range('2014-01-01','2015-01-03')
    raw = pd.DataFrame(dict(ticker='T',vremya=dates+pd.Timedelta(hours=11),
                            open=100.,high=100.,low=100.,close=100.,volume=1.))
    sources = dict(original_raw=raw.copy(),normalized_raw=raw.copy(),
        original_dividends=pd.DataFrame(columns=['ticker','last_cum','dps']),
        normalized_dividends=pd.DataFrame(columns=['ticker','last_cum','dps']),
        index_days=pd.DataFrame(),index_bars=pd.DataFrame(),
        rate_base_nominal=nominal,rate_adjusted_nominal=R.adjust_nominal(nominal),
        rate_view_proof=R.proof())
    def calendar(steps,start,end):
        ix = pd.date_range(start,end)
        return steps.reindex(steps.index.union(ix)).ffill().reindex(ix)
    def market(raw_,index,rate,**kwargs):
        bars = raw_.drop(columns='ticker').copy();bars['den'] = bars.vremya.dt.normalize();bars['div'] = 0.
        return dict(bary={'T':bars},bumagi=['T'],stavka=rate.copy(),setka=pd.DatetimeIndex(bars.vremya),dni=pd.DatetimeIndex(bars.den))
    data = types.SimpleNamespace(_v_kalendar=calendar,sobrat_rynok=market)
    div = types.SimpleNamespace(dobavit_stolbcy=lambda b,d:b.assign(div=0.,zapret_div=False))
    return C.assemble_views(sources,data,div,pd.Timestamp('2015-01-03'))


def rate_book_evidence(tmp_path,monkeypatch,nominal):
    B = importlib.import_module('c104_book');CB = importlib.import_module('c105_book')
    B.finance() # import financial primitives only; no history/API calls
    I = importlib.import_module('c_ispolnenie')
    monkeypatch.setattr(B,'finance',lambda:(types.SimpleNamespace(_plecho=lambda *args:None),I))
    full,standard,original,sources = rate_markets(nominal)
    outputs = []
    for label,market in [('new',full),('normalized_standard',standard),('normalized_full',full),('original_reference',original),('original_cut',original)]:
        positions = {t:np.zeros(len(b)) for t,b in market['bary'].items()}
        tables = CB.assemble(market,positions)
        view = dict(tables=tables,market=market,metadata={});CB.rate_evidence(view)
        folder = tmp_path/label;folder.mkdir()
        for key in ['rate']+['c105_'+k for k in market['c105_rate_evidence']]:
            tables[key].to_parquet(folder/(key+'.parquet'),index=False)
        saved = pd.read_parquet(folder/'rate.parquet')
        outputs.append((label,market,saved,view['metadata']))
    return outputs,sources
