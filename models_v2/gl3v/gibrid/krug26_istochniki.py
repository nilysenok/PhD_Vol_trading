"""Подготовка ограниченных источников К29 без сетевых вызовов."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from . import puti

DOC = puti.REPO / "docs/plany/gibrid/krug_26"
FIRST = pd.Timestamp("2014-01-01")
LAST = pd.Timestamp("2026-02-03")
CBR = "https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=01/01/2014&date_req2=03/02/2026&VAL_NM_RQ="
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=2014-01-01&coed=2026-02-03"
SOURCES = {
    "usd": (CBR + "R01235", "R01235", "xml"),
    "eur": (CBR + "R01239", "R01239", "xml"),
    "vix": (FRED, "VIXCLS", "csv"),
}
LAYERS = ("vr", "vo", "gr")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_cbr(path, code):
    root = ElementTree.parse(path).getroot()
    if (root.get("ID"), root.get("DateRange1"), root.get("DateRange2")) != (
        code, FIRST.strftime("%d.%m.%Y"), LAST.strftime("%d.%m.%Y")
    ):
        raise ValueError(f"неожиданный диапазон или код валюты: {path}")
    data = []
    for row in root.findall("Record"):
        value = Decimal(row.findtext("Value").replace(",", "."))
        value /= Decimal(row.findtext("Nominal"))
        data.append((row.get("Date"), str(value)))
    panel = pd.DataFrame(data, columns=["date", "value"])
    panel["date"] = pd.to_datetime(panel["date"], format="%d.%m.%Y")
    return panel


def read_fred(path):
    return pd.read_csv(path, parse_dates=["observation_date"], na_values=["."]).rename(
        columns={"observation_date": "date", "VIXCLS": "value"})


def verify(panel, name):
    if (panel.empty or panel["date"].isna().any()
            or panel["date"].duplicated().any()
            or not panel["date"].is_monotonic_increasing
            or not panel["date"].between(FIRST, LAST).all()):
        raise ValueError(f"неожиданные даты источника {name}")
    values = pd.to_numeric(panel["value"])
    if not (np.isfinite(values) & values.gt(0)).all():
        raise ValueError(f"неположительный или пропущенный уровень источника {name}")


def normalize():
    manifest = {}
    for name, (url, code, ext) in SOURCES.items():
        src = Path(f"/tmp/phd_gibrid_{name}.{ext}")
        panel = read_cbr(src, code) if ext == "xml" else read_fred(src)
        missing = int(panel["value"].isna().sum())
        panel = panel.dropna(subset=["value"])
        verify(panel, name)
        dest = DOC / f"SOURCE_{name.upper()}.csv"
        panel.to_csv(dest, index=False, date_format="%Y-%m-%d")
        manifest[name] = dict(
            url=url, source_id=code, requested_from=str(FIRST.date()),
            requested_to=str(LAST.date()), first=str(panel["date"].iloc[0].date()),
            last=str(panel["date"].iloc[-1].date()), observations=len(panel),
            missing_dropped=missing, source_sha256=digest(src),
            normalized_file=dest.name, normalized_sha256=digest(dest),
        )
    (DOC / "SOURCES.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load():
    manifest = json.loads((DOC / "SOURCES.json").read_text())
    loaded = {}
    for name, (url, code, _) in SOURCES.items():
        path = DOC / manifest[name]["normalized_file"]
        item = manifest[name]
        if (item["url"] != url or item["source_id"] != code
                or digest(path) != item["normalized_sha256"]):
            raise ValueError(f"изменился источник {name}")
        loaded[name] = pd.read_csv(path, parse_dates=["date"]).set_index("date")["value"]
        verify(loaded[name].reset_index(), name)
        values = loaded[name]
        if (len(values) != item["observations"] or str(values.index[0].date()) != item["first"]
                or str(values.index[-1].date()) != item["last"]):
            raise ValueError(f"диапазон не совпадает с паспортом {name}")
    return loaded


def features(source):
    log = {name: np.log(source[name]) for name in ("usd", "eur")}
    vols = [series.diff().pow(2).rolling(5).mean().pow(0.5) for series in log.values()]
    changes = [series.diff(5) for series in log.values()]
    return {"vr": ((vols[0] + vols[1]) / 2).dropna(),
            "vo": ((changes[0] + changes[1]) / 2).dropna(), "gr": source["vix"]}


def states(source):
    labels = {}
    for name, series in features(source).items():
        threshold = series.shift(1).rolling(252).quantile(0.9, interpolation="linear")
        tail = series.gt(threshold)
        if name == "vo":
            tail &= series.gt(0)
        labels[name] = tail.astype(float).where(threshold.notna()).rename(name)
    return labels


def attach(rows, labels):
    out = rows.copy()
    d = pd.DataFrame({"lookup": sorted(out["date"].unique())}).rename(columns={"lookup": "date"})
    d["lookup"] = d["date"] - pd.Timedelta(days=2)
    for name, state in labels.items():
        labelled = state.reset_index().rename(columns={"date": "observation"})
        labelled["observation"] = labelled["observation"].astype(d["lookup"].dtype)
        linked = pd.merge_asof(d, labelled, left_on="lookup", right_on="observation",
                               tolerance=pd.Timedelta(days=8))
        out[name] = out["date"].map(linked.set_index("date")[name])
    return out


if __name__ == "__main__":
    normalize()
