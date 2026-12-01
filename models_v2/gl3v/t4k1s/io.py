"""Р8d-K1S: запись и чтение рядов K1s (`data/regen/gl3v/T4/T4K1SH{h}.<id>.{dev,full}_h{h}.parquet`; перестановки — `.json`) и проверка записанного (`check_dev`, только чтение).

Формат и правила записи — как у `t4k1.io` (`os.link` из временного файла, перезапись иным содержимым — отказ, шапка: id, sha кода и входов, окно). Столбцы: date, ticker, tp, y, lnf (ln F слоя), lb0 (ln F⁰ базы), g2;
у справочных `X.<модель>` — g2 и по зёрнам `lb_s<j>`, `lnf_s<j>`. Прежние ряды `T4K1H*` не читаются и не пишутся."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t4k1 import calc as C0, inp, io as I0
from models_v2.gl3v.t4k1s import calc as CA, ladder as LD

OUT, TOL, KEY = I0.OUT, I0.TOL, I0.KEY
write_series, write_json, frame_main, frame_ref = I0.write_series, I0.write_json, I0.frame_main, I0.frame_ref


def path_of(h: int, i: str, scope: str = "dev", out: Path = OUT) -> Path:
    ext = "json" if i in LD.PERM else "parquet"
    return Path(out) / f"T4K1SH{h}.{i}.{scope}_h{h}.{ext}"


def meta_now(h: int, i: str, scope: str) -> dict:
    from models_v2.gl3v.t4k1s import reg as RG
    return dict(id=f"T4K1SH{h}.{i}" + (".full" if scope == "full" else ""), code_sha=RG.code_sha(), params_sha=RG.params_sha(), window=("dev: t⁺ <= 2021-12-31" if scope == "dev" else "full 2017-2025"),
                status=f"S-K1s (замена K1, (133)) h{h}, {i}, {scope}; исследовательская; после просмотра строгой версии проверяющим VERIFY_K1")


def dev_files(u: dict) -> dict:
    key, lb0, out = u["key"], u["key"]["lb0"].to_numpy(float), {}
    for k in CA.VARIANTS:
        out[k] = frame_main(key, u["ser"][k], lb0, u["g2"][k])
    for k, v in u["perm"].items():
        out[k] = v | dict(n_events=u["n_events"]["strict"])
    if u["simple"]:
        out[LD.SIMPLE] = frame_main(key, u["simple"]["lnf"], u["simple"]["lb0"], u["g2"]["K1"])
    for n, r in u["refs"].items():
        out[f"X.{n}"] = frame_ref(key, r, u["g2"]["K1"])
    return out


def write_dev(u: dict, out: Path = OUT, log=print) -> int:
    h, n = u["h"], 0
    for i, v in dev_files(u).items():
        p = path_of(h, i, "dev", out)
        log(f"h{h} {i}: " + (write_json(p, v) if i in LD.PERM else write_series(p, v, meta_now(h, i, "dev"))))
        n += 1
    return n


def record_all(u: dict, path: Path = reestr.REESTR) -> int:
    n = 0
    for i, v in CA.record_values(u).items():
        reestr.record(LD.pid(u["h"], i), float(v), path, h=u["h"])
        n += 1
    return n


def read_series(h: int, i: str, scope: str = "dev", out: Path = OUT) -> tuple:
    import pyarrow.parquet as pq
    t = pq.read_table(path_of(h, i, scope, out))
    return t.to_pandas(), {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items() if k != b"pandas"}


def read_json(h: int, i: str, out: Path = OUT) -> dict:
    import json
    return json.loads(path_of(h, i, "dev", out).read_text(encoding="utf-8"))


def load_dev(h: int, out: Path = OUT) -> dict:
    """Dev-ряды h из файлов: key, ser (B0 + варианты), g2, simple, refs, perm — как в `calc.compute` (без пересчёта)."""
    ser, g2, key, lb0 = {}, {}, None, None
    for k in CA.VARIANTS:
        d, meta = read_series(h, k, "dev", out)
        if meta.get("id") != f"T4K1SH{h}.{k}":
            raise ValueError(f"h{h}: чужая шапка файла {k}")
        key = d[KEY].reset_index(drop=True) if key is None else key
        lb0 = d["lb0"].to_numpy(float) if lb0 is None else lb0
        ser[k], g2[k] = d["lnf"].to_numpy(float), d["g2"].to_numpy(float)
    ser["B0"] = lb0
    u = dict(h=h, scope="dev", key=key.assign(lb0=lb0), ser=ser, g2=g2, simple=None, refs={}, perm={})
    if path_of(h, LD.SIMPLE, "dev", out).exists():
        d, _ = read_series(h, LD.SIMPLE, "dev", out)
        u["simple"] = dict(base=inp.base_ids(h, "simple")[0], lb0=d["lb0"].to_numpy(float), lnf=d["lnf"].to_numpy(float))
    for n in inp.MODELS_OF[h]:
        d, _ = read_series(h, f"X.{n}", "dev", out)
        j = sorted(int(c[4:]) for c in d.columns if c.startswith("lb_s"))
        u["refs"][n] = dict(name=n, lnf0=[d[f"lb_s{x}"].to_numpy(float) for x in j], lnf=[d[f"lnf_s{x}"].to_numpy(float) for x in j])
    for k in LD.PERM:
        u["perm"][k] = read_json(h, k, out)
    return u


def check_dev(h: int, out: Path = OUT, path: Path = reestr.REESTR) -> list:
    """Только чтение: ряды пересчитаны из входов и сверены с файлами; реестр — пары и результаты."""
    bad = []
    try:
        old = load_dev(h, out)
    except (FileNotFoundError, ValueError) as e:
        return [f"h{h}: нет рядов или чужая шапка ({e})"]
    new = CA.compute(h, "dev", True, True, True, lambda *_: None)
    for k in CA.VARIANTS + ("B0",):
        dv = float(np.abs(old["ser"][k] - new["ser"][k]).max())
        if not dv <= TOL:
            bad.append(f"h{h} {k}: пересчёт из входа отличается на {dv:.2e}")
    for k in CA.VARIANTS:
        if not np.array_equal(old["g2"][k], new["g2"][k]):
            bad.append(f"h{h} {k}: g² не совпал с пересчётом")
    for k in LD.PERM:
        a, b = old["perm"][k], new["perm"][k]
        if a["seeds"] != b["seeds"] or any(abs(x - y) > 1e-15 for x, y in zip(a["m17_perm"], b["m17_perm"])) or abs(a["p"] - b["p"]) > 1e-15:
            bad.append(f"h{h} {k}: перестановки не совпали с пересчётом")
    for n, r in new["refs"].items():
        if any(float(np.abs(x - y).max()) > TOL for x, y in zip(old["refs"][n]["lnf"], r["lnf"])):
            bad.append(f"h{h} X.{n}: ряд не совпал с пересчётом")
    if new["simple"] and float(np.abs(old["simple"]["lnf"] - new["simple"]["lnf"]).max()) > TOL:
        bad.append(f"h{h} {LD.SIMPLE}: ряд не совпал с пересчётом")
    return bad + check_registry(new, h, path)


def check_registry(u: dict, h: int, path: Path = reestr.REESTR) -> list:
    rows = reestr.read(path)
    reg = {r["id"] for r in rows if r["kind"] == "reg" and r["h"] == str(h)}
    res = {r["id"]: r for r in rows if r["kind"] == "res" and r["h"] == str(h)}
    bad = []
    for i, v in CA.record_values(u).items():
        pid = LD.pid(h, i)
        if pid not in reg:
            bad.append(f"{pid}: не зарегистрирована")
        elif pid not in res:
            bad.append(f"{pid}: результат не записан")
        elif res[pid]["qlike_dev"] != repr(float(v)):
            bad.append(f"{pid}: результат реестра {res[pid]['qlike_dev']} ≠ D1 ряда {float(v)!r}")
    return bad


def write_full(u: dict, out: Path = OUT, log=print) -> int:
    h, key = u["h"], u["key"]
    files = {"K1": frame_main(key, u["lnf"], key["lb0"].to_numpy(float), u["g2"]), f"X.{u['name']}": frame_ref(key, u["ref"], u["g2"])}
    for i, d in files.items():
        log(f"h{h} {i} full: " + write_series(path_of(h, i, "full", out), d, meta_now(h, i, "full")))
    return len(files)


def record_full(u: dict, path: Path = reestr.REESTR) -> None:
    h, key = u["h"], u["key"]
    q = evalq.qlike(key["y"].to_numpy(float), np.exp(u["lnf"]))
    reestr.record(f"{LD.PREFIX[h]}K1.full", float(C0.d1_of_q(key, q, tuple(range(2017, 2026)))), path, h=h)
    reestr.record(f"{LD.PREFIX[h]}X.{u['name']}.full", float(u["ref"]["d1"]), path, h=h)


def load_full(h: int, name: str, out: Path = OUT) -> dict:
    """Full-ряды h из файлов: key (date, ticker, tp, y, lb0), g2, lnf K1s, зёрна модели (lnf0, lnf)."""
    d, meta = read_series(h, "K1", "full", out)
    if meta.get("id") != f"T4K1SH{h}.K1.full":
        raise ValueError(f"h{h}: чужая шапка full-файла")
    r, _ = read_series(h, f"X.{name}", "full", out)
    j = sorted(int(c[4:]) for c in r.columns if c.startswith("lb_s"))
    return dict(h=h, name=name, key=d[KEY + ["lb0"]], g2=d["g2"].to_numpy(float), lnf=d["lnf"].to_numpy(float),
                ref=dict(lnf0=[r[f"lb_s{x}"].to_numpy(float) for x in j], lnf=[r[f"lnf_s{x}"].to_numpy(float) for x in j]))
