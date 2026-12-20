"""Audit signed bars, dated depository messages and optional bounded ISS responses."""
import csv, hashlib, json, ssl, sys, time, urllib.error, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[2]
BARS = ROOT.parent / "PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m"
RAW = ROOT / "data/regen/gl3v_gibrid"
TAGS = pd.read_csv(DOC / "g006/personal/INPUT_AUDIT.csv").query('source_id=="S02"').set_index(["ticker", "block"])
NAMES = sorted(set(TAGS.index.get_level_values(0)))
DATES = {"2014-06-09", "2018-06-01"}
YEARS = range(2014, 2019)
ISS = "https://iss.moex.com/iss/"
BOARD = "engines/stock/markets/shares/boards/TQBR/securities/"
FIELDS = "timestamp open high low close volume".split()
CAPIN = "d26d2d0231b7c39f92cc738512ba54103519e4405d68b5bd703e9788ca8ecf31"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def events():
    rows = []
    for year in YEARS:
        for folder, label in [("meetings", "READ"), ("disclosure_g005", "DVCA")]:
            if label == "DVCA" and year < 2016:
                continue
            with (DOC / folder / f"{label}_{year}.csv").open() as stream:
                for r in csv.DictReader(stream):
                    d = date.fromisoformat(r["time"][:10])
                    assert d.year == year and str(d + timedelta(days=1)) == r["known"]
                    file = f"{year}/{int(r['id'])}.html"
                    path = RAW / "disclosure_g005" / file
                    if not path.exists():
                        path = RAW / folder / file
                    assert sha(path.read_bytes()) == r["sha256"]
                    if label == "READ":
                        if r["code"] not in ("MEET", "XMET") or not r["ticker"]:
                            continue
                        due = r["plan"] if r["status"] == "plan" else ""
                    else:
                        due = r["record"] if (r["cancel"] == "False" and r["currency"] == "RUB"
                                               and float(r["dps"] or "0") > 0) else ""
                    assert r["ticker"] in NAMES and r["ref"]
                    lead = (date.fromisoformat(due) - date.fromisoformat(r["known"])).days if due else -1
                    rows.append((year, r["ticker"], label, r["ref"], lead))
    return pd.DataFrame(rows, columns=["year", "name", "kind", "ref", "lead"])


def bars(name):
    data = pd.read_parquet(BARS / f"{name}.parquet", columns=FIELDS, filters=[
        ("timestamp", ">=", pd.Timestamp("2014-01-01")), ("timestamp", "<=", pd.Timestamp("2018-12-31 23:59:59"))])
    data.insert(0, "ticker", name)
    data = data.astype(dict(timestamp="datetime64[ns]", **{k: "float64" for k in FIELDS[1:]})).sort_values("timestamp")
    yr = data.timestamp.dt.year
    assert data.timestamp.is_unique and yr.isin(YEARS).all()
    for block, index in zip("ABCD", [yr <= 2015, yr == 2016, yr <= 2017, yr == 2018]):
        row = TAGS.loc[(name, block)]
        assert index.sum() == row.rows
        assert sha(pd.util.hash_pandas_object(data[index], index=False).to_numpy().tobytes()) == row.sha256_normalized
    return data.set_index("timestamp").drop(columns=["ticker"])


def fetch(path, ctx):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(ISS + path, context=ctx, timeout=15) as result:
                assert result.status == 200 and result.url == ISS + path
                return json.loads(result.read())
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def daily(name, ctx):
    url = f"history/{BOARD}{name}.json?from=2014-06-09&till=2018-12-31&iss.meta=off&iss.only=history,history.cursor"
    url += "&history.columns=SECID,BOARDID,TRADEDATE,NUMTRADES,VALUE,VOLUME,WAPRICE,TRADINGSESSION,CURRENCYID&start="
    data, total = [], None
    while total is None or len(data) < total:
        response = fetch(url + str(len(data)), ctx)
        i, n, size = response["history.cursor"]["data"][0]
        page = response["history"]["data"]
        assert total in (None, n) and i == len(data) and len(page) == min(size, n-i) > 0
        total = n
        data.extend(page)
    q = pd.DataFrame(data, columns=response["history"]["columns"])
    assert q.SECID.eq(name).all() and q.BOARDID.eq("TQBR").all() and q.TRADEDATE.is_unique
    assert q.TRADEDATE.between("2014-06-09", "2018-12-31").all()
    return q.set_index("TRADEDATE").sort_index()


def candles(name, day, ctx, data, volume):
    assert day in DATES
    path = f"{BOARD}{name}/candles.json?from={day}&till={day}&interval=10&iss.meta=off"
    q = fetch(path, ctx)["candles"]
    frame = pd.DataFrame(q["data"], columns=q["columns"])
    assert len(frame) < 100 and frame.begin.str.startswith(day).all()
    frame.index = pd.to_datetime(frame.begin)
    local = data[data.index.strftime("%Y-%m-%d") == day]
    assert frame.index.is_unique
    common = local.index.intersection(frame.index)
    same = (frame.loc[common, FIELDS[1:]] == local.loc[common]).all(axis=1)
    if len(frame) != len(local) or name == "SBER":
        print(name, day, "VOLUME vs candles vs local", volume, frame.volume.sum(), local.volume.sum(), flush=True)
    return dict(sample=day, sample_n=len(frame), sample_local=len(local), sample_same=int(same.sum()),
                candles_sha=sha(json.dumps(q, separators=(",", ":")).encode()))


def audit(name, table, ctx, diagnostics):
    data = bars(name)
    if ctx:
        book = daily(name, ctx)
    for year in YEARS:
        frame = data[data.index.year == year]
        minute = frame.index.hour * 60 + frame.index.minute
        grid = (minute >= 600) & (minute <= 1100) & (minute % 10 == 0)
        volume = frame.volume.groupby(frame.index.strftime("%Y-%m-%d")).sum()
        invalid = (frame.low > frame[["open", "close"]].min(axis=1)) | (frame.high < frame[["open", "close"]].max(axis=1))
        row = dict(ticker=name, year=year, days=len(volume), bars=len(frame), slots=int(grid.sum()),
                   missing=51*len(volume)-int(grid.sum()), bad=int(invalid.sum()), nonpos=int((frame.volume <= 0).sum()),
                   nonfinite=int((~np.isfinite(frame)).any(axis=1).sum()))
        for kind in ("READ", "DVCA"):
            subset = table[(table.name == name) & (table.year == year) & (table.kind == kind)]
            row.update({kind: len(subset), kind+"_refs": subset.ref.nunique(),
                        kind+"_advance": subset.loc[subset.lead > 0, "ref"].nunique(),
                        kind+"_22cal": subset.loc[subset.lead >= 22, "ref"].nunique()})
        if ctx:
            q = book[book.index.str.startswith(str(year))]
            both = q.index.intersection(volume.index)
            pos = q[["NUMTRADES", "VALUE", "VOLUME", "WAPRICE"]].gt(0).all(axis=1)
            assert set(q.index[pos]) == set(volume.index)
            for day in both:
                key = "before" if day < "2015-06-01" else "after"
                sign = int(np.sign(q.at[day, "VOLUME"] - volume.at[day]))
                diagnostics[key, sign] += 1
            row.update(iss_days=len(q), common=len(both), same_vol=int((q.VOLUME.loc[both] == volume.loc[both]).sum()),
                       session="|".join(map(str, sorted(q.TRADINGSESSION.unique()))), currency="|".join(sorted(q.CURRENCYID.unique())),
                       complete=int(q[["NUMTRADES", "VALUE", "VOLUME", "WAPRICE"]].gt(0).all(axis=1).sum()),
                       history_sha=sha(q.to_csv().encode()))
            if year in (2014, 2018):
                day = min(DATES) if year == 2014 else max(DATES)
                row.update(candles(name, day, ctx, frame, q.at[day, "VOLUME"]))
        yield row


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--live"], ["--write"]):
        raise SystemExit("Use no option for local checks, --live for ISS, --write to create once")
    table, ctx = events(), None
    assert len(NAMES) == 17 and len(TAGS) == 68
    if sys.argv[1:]:
        pem = urllib.request.urlopen("https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt",
                                     timeout=15).read().decode("ascii")
        assert pem.count("BEGIN CERTIFICATE") == 1 and sha(ssl.PEM_cert_to_DER_cert(pem)) == CAPIN
        ctx = ssl.create_default_context(cadata=pem)
    checks = {n: Counter() for n in NAMES}
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = pool.map(lambda name: list(audit(name, table, ctx, checks[name])), NAMES)
        rows = pd.DataFrame([row for group in groups for row in group])
    path = HERE / "liquidity.csv"
    if "--write" in sys.argv:
        rows.to_csv(path, index=False, mode="x")
    frozen = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert frozen[rows.columns].to_csv(index=False) == rows.to_csv(index=False)
    assert len(rows) == 85 and frozen["sample"].ne("").sum() == 34
    if ctx:
        print("ISS less/equal/more than S02 by auction regime", sum(checks.values(), Counter()))
    for kind in ("READ", "DVCA"):
        panel = table[table.kind == kind]
        refs = panel.groupby(["name", "ref"]).lead.max()
        print(kind, len(refs), "advance", sum(refs > 0), "22 calendar days", sum(refs >= 22),
              "unobserved", sorted(set(NAMES)-set(panel.name)))
    print("PASS 68 S02 hashes,", len(table), "messages, 85 rows,", "live" if ctx else "local")
