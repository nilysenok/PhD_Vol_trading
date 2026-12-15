"""Bounded R10A IO. No source parquet is opened without early-only launch."""
from pathlib import Path
import hashlib,io,csv,subprocess
import pandas as pd
from model import TICKERS

PROJECT=Path(__file__).resolve().parents[6]
DOC=PROJECT/'docs/plany/gibrid'
HERE=Path(__file__).resolve().parent
CARD=DOC/'g006/reserve/R10A.md'
S01=PROJECT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
BARS=PROJECT.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'
ENDS=('2016-12-31','2018-12-31')
FIELDS=['timestamp','open','high','low','close','volume']
EXPECT={'2016-12-31':(10955,'48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),'2018-12-31':(19557,'71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}


def sha(data):return hashlib.sha256(pd.util.hash_pandas_object(data,index=False).to_numpy().tobytes()).hexdigest()


def passports():
    """Metadata only; allowed before real data gate."""
    old=DOC/'proverka/early_519/INPUTS.csv'
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='60ef8ba474bb7fd963fdee6cb34f3259473d47723393c3591d5ea19e6159ba39'
    with (DOC/'deep_530/sources.csv').open() as f:rows=[x for x in csv.DictReader(f) if x['end'] in ENDS]
    rows.sort(key=lambda x:(x['end'],x['ticker']));assert len(rows)==34
    text=io.StringIO();w=csv.DictWriter(text,fieldnames=['end','ticker','rows','sha256'],lineterminator='\n');w.writeheader();w.writerows(rows)
    assert hashlib.sha256(text.getvalue().encode()).hexdigest()=='cfc5d5806c25863b739d6e261638a2f66907716a3ba93d68d18aa9c6aadd5516'
    card=CARD.read_bytes();assert card==subprocess.check_output(['git','show','aeea24396:docs/plany/gibrid/g006/reserve/R10A.md'],cwd=PROJECT)
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=PROJECT,text=True).strip();assert branch=='gl3-v-gibrid'
    return {(r['end'],r['ticker']):r for r in rows},hashlib.sha256(card).hexdigest()


def load(end,approved=False):
    if not approved:raise PermissionError('Explicit early-only launch required before any real table read')
    if end not in ENDS:raise ValueError('Only2016/2018 prefixes permitted')
    refs,card_sha=passports();endday=pd.Timestamp(end);start=pd.Timestamp('2014-01-01')
    raw=pd.read_parquet(S01,columns=['ticker','date','rv'],filters=[('date','>=',start),('date','<=',endday)])
    raw=raw.loc[raw.ticker.isin(TICKERS)].sort_values(['ticker','date']).reset_index(drop=True)
    assert raw.date.between(start,endday).all() and raw.ticker.nunique()==17 and not raw.duplicated(['ticker','date']).any()
    assert (len(raw),sha(raw))==EXPECT[end]
    records=[dict(end=end,source='S01_RV_P000',ticker='ALL',rows=len(raw),sha256=sha(raw))];bars={}
    for name in TICKERS:
        table=pd.read_parquet(BARS/(name+'.parquet'),columns=FIELDS,filters=[('timestamp','>=',start),('timestamp','<',endday+pd.Timedelta(days=1))])
        assert table.timestamp.ge(start).all() and table.timestamp.lt(endday+pd.Timedelta(days=1)).all()
        norm=table.astype({f:'float64' for f in FIELDS[1:]}).copy();norm.timestamp=norm.timestamp.astype('datetime64[ns]');norm.insert(0,'ticker',name);norm=norm.sort_values('timestamp').reset_index(drop=True)
        ref=refs[end,name];assert len(norm)==int(ref['rows']) and sha(norm)==ref['sha256']
        records.append(dict(end=end,source='BARS_S02_P000',ticker=name,rows=len(norm),sha256=sha(norm)));bars[name]=table
    return raw,bars,pd.DataFrame(records),card_sha
