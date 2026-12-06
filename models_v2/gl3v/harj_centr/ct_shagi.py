"""HARJ-CENTR: шаги порядка круга — регистрация → контроль воспроизведения K11.Jl15 → dev (`DEV.csv` + sha256) → full и тест 2019 (только после `DEV.csv`). Каждый шаг сам проверяет предшествующий. Панель грузит `LOAD`
(тесты подменяют); пути проверяет охрана до чтения. Каждое число full и теста проходит через реестр и счётчик (`view`): пара без регистрации не считается, повтор числа счётчик не увеличивает, печати без записи нет."""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_k3 import k3_dvizhok as D

from . import ct_dvizhok as CD, ct_metr as M, ct_ohrana as OH, ct_reestr as RE, ct_reg as R, ct_spec as S

LOAD = None  # None — боевая загрузка панели; тесты подменяют
DEV_CSV, DEV_SHA, KONTROL = "DEV.csv", "DEV.sha256", "KONTROL.json"
_MEMO: OrderedDict = OrderedDict()
_PANELS: dict = {}
TOL_VIEW = 1e-12


def reset() -> None:
    _MEMO.clear()
    _PANELS.clear()


def load_panel(scope: str) -> pd.DataFrame:
    OH.check_path(data.FEATURES_DISS)
    return D.load_panel(scope)


def panel(scope: str) -> pd.DataFrame:
    if scope not in _PANELS:
        _PANELS[scope] = (LOAD or load_panel)(scope)
    return _PANELS[scope]


def engine(c: S.Kl, h: int, scope: str) -> dict:
    """Ряд клетки движком (в памяти): допуск — n ≥ 250 у каждой бумаги на каждом якоре, ранг, закрытость обучения, прогнозы конечны и > 0. Память — только последние 12 рядов; ключ — id и ВСЕ поля клетки."""
    k = (c.id, c.fields, h, scope, S.P.N_MIN)
    if k not in _MEMO:
        try:
            fr, info = CD.run_test(panel("full"), c, h) if scope == "test" else CD.forecast(panel("dev" if scope == "dev" else "full"), c, h, scope)
            ok = bool(np.isfinite(fr["f"].to_numpy()).all() and (fr["f"].to_numpy() > 0).all())
            _MEMO[k] = {"adm": ok, "error": "" if ok else "прогноз не конечен или ≤ 0", "fr": fr, "info": info}
        except (D.Inadmissible, D.PitError) as e:
            _MEMO[k] = {"adm": False, "error": str(e)}
        while len(_MEMO) > 12:
            _MEMO.popitem(last=False)
    return _MEMO[k]


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Побитно: те же первые столбцы `b`, длина и значения (NaN равны NaN)."""
    if list(a.columns[:len(b.columns)]) != list(b.columns) or len(a) != len(b):
        return False
    for k in b.columns:
        x, y = a[k].to_numpy(), b[k].to_numpy()
        if not (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else bool((x == y).all())):
            return False
    return True


def control(n: int) -> dict:
    """Клетка по умолчанию пересчитана движком на dev, full и тесте 2019 и побитно равна рядам K11.Jl15 (`POD/K11`): {имя: ok}."""
    c, res = S.default_cell(n), {}
    for h in S.HORIZONS:
        for scope in ("dev", "full"):
            r = engine(c, h, scope)
            res[f"h{h}.{scope}"] = bool("fr" in r and same_frame(r["fr"], pd.read_parquet(S.POD_REF / f"K11.Jl15.h{h}.{scope}.parquet")))
        r = engine(c, h, "test")
        res[f"h{h}.test2019"] = bool("fr" in r and same_frame(r["fr"], pd.read_parquet(S.POD_REF / f"K11.Jl15.T2019_h{h}.parquet")))
    return res


def cmd_control(n: int) -> list:
    f = S.docs(n) / KONTROL
    if f.exists():
        return ["контроль уже записан"]
    res = control(n)
    f.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    if not all(res.values()):
        S.die(f"контроль воспроизведения K11.Jl15 не прошёл: {[k for k, v in res.items() if not v]} — счёт остановлен")
    return [f"контроль K11.Jl15 побитно: {sum(res.values())} из {len(res)}"]


def need_control(n: int) -> None:
    f = S.docs(n) / KONTROL
    if not f.exists() or not all(json.loads(f.read_text(encoding="utf-8")).values()):
        S.die("контроль воспроизведения не пройден или не записан: счёт остановлен")


def sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def csv_text(rows: list, status: str) -> str:
    return status + "\n" + pd.DataFrame(rows).to_csv(index=False)


def dev_rows(n: int, cells) -> list:
    rows = []
    for c in cells:
        for h in S.HORIZONS:
            r = engine(c, h, "dev")
            row = {"id": c.id, "h": h, "adm": r["adm"], "error": r["error"]}
            if "fr" in r:
                nn = [m["n"] for a in r["info"].values() for t, m in a.items() if t != "_pit"]
                row.update({"m17_dev": M.m17_dev(r["fr"]), "n_rows": len(r["fr"]), "n_min": min(nn), "repl": int(r["fr"]["repl"].sum()), "series_sha": CD.series_sha(r["fr"])})
            rows.append(row)
    return rows


DEV_STATUS = "# статус: разработка; dev (дата цели ≤ 31.12.2021); full и тест 2019 не считались"


def cmd_dev(n: int, cells) -> list:
    R.need_registered(n, cells)
    need_control(n)
    if (S.docs(n) / DEV_CSV).exists():
        return ["dev уже считался (DEV.csv есть)"]
    rows = dev_rows(n, cells)  # весь счёт dev — до первой записи
    for r in rows:
        if "m17_dev" in r:
            RE.record(n, r["id"], r["h"], "dev", r["m17_dev"], r["series_sha"])
    text = csv_text(rows, DEV_STATUS)
    (S.docs(n) / DEV_CSV).write_text(text, encoding="utf-8")
    (S.docs(n) / DEV_SHA).write_text(sha_text(text) + "\n", encoding="utf-8")
    return [f"{r['id']} h{r['h']}: dev {r.get('m17_dev', float('nan')):.6f} допущена {r['adm']} {r['error']}" for r in rows]


def dev_gate(n: int) -> pd.DataFrame:
    """Условие full и теста 2019: DEV.csv записан, его sha256 совпадает с записанным, контроль ok; иначе отказ."""
    d, s = S.docs(n) / DEV_CSV, S.docs(n) / DEV_SHA
    if not d.exists() or not s.exists():
        S.die("full до записи таблицы dev (DEV.csv / DEV.sha256 нет)")
    if sha_text(d.read_text(encoding="utf-8")) != s.read_text().strip():
        S.die("DEV.csv изменён после записи sha256")
    need_control(n)
    return pd.read_csv(d, comment="#")


def view(n: int, cid: str, h: int, scope: str, make) -> tuple:
    """Число пары через реестр: (число, признак новой информации). Пара не зарегистрирована — отказ ДО вычисления (`make` не вызывается). `make()` → (число, sha ряда, новая информация).
    Число уже записано — счёт не растёт, возвращается записанное; пересчёт обязан его повторить."""
    rows = RE.read()
    if not RE.has_reg(cid, h, rows):
        S.die(f"пара ({cid}, h{h}) не зарегистрирована до счёта: число не считается")
    value, sha, new_info = make()
    old = RE.result(cid, h, scope, rows)
    if old is not None:
        if abs(float(old["value"]) - value) > TOL_VIEW * max(1.0, abs(value)):
            S.die(f"({cid}, h{h}, {scope}): число {value!r} не равно записанному {old['value']}")
        return float(old["value"]), int(old["new_info"])
    RE.record(n, cid, h, scope, value, sha, new_info)
    return value, new_info


def cell_numbers(n: int, c: S.Kl, seen: set, record: bool = True) -> dict:
    """Три числа full (А и Б), три числа теста — через реестр (`record`; без записи — только `--check`, числа сверяются с реестром); замены; признак новой информации теста (ряд теста не встречался раньше: `seen` — {(h, sha)}
    базовой и прежних клеток). Недопущенная клетка — {'adm': False, 'error'}."""
    out = {"adm": True, "error": "", "full": {}, "full_b": {}, "test": {}, "sha_full": {}, "sha_test": {}, "zam": {}, "zam_up": {}, "zam_t": {}, "zam_up_t": {}, "new_info": {}, "frames": {}}
    for h in S.HORIZONS:
        r, rt = engine(c, h, "full"), engine(c, h, "test")
        if not (r["adm"] and rt["adm"]):
            return {"adm": False, "error": r["error"] or rt["error"]}
        fr, ft = r["fr"], rt["fr"]
        sha_f, sha_t = CD.series_sha(fr), CD.series_sha(ft)
        new = int((str(h), sha_t) not in seen)
        mk_f, mk_t = (lambda fr=fr, sha_f=sha_f: (M.m17_full(fr), sha_f, 1)), (lambda ft=ft, sha_t=sha_t, new=new: (M.m17_test(ft), sha_t, new))
        if record:
            out["full"][h], _ = view(n, c.id, h, "full", mk_f)
            out["test"][h], out["new_info"][h] = view(n, c.t2019_id, h, "test2019", mk_t)
        else:
            (out["full"][h], _, _), (out["test"][h], _, out["new_info"][h]) = mk_f(), mk_t()
        out["full_b"][h] = M.m17_full_b(fr)
        out["sha_full"][h], out["sha_test"][h] = sha_f, sha_t
        seen.add((str(h), sha_t))
        yr = pd.to_datetime(ft["date"]).dt.year == S.P.TEST_YEAR
        out["zam"][h], out["zam_up"][h] = int(fr["repl"].sum()), int(fr["up"].sum())
        out["zam_t"][h], out["zam_up_t"][h] = int(ft["repl"][yr].sum()), int(ft["up"][yr].sum())
        out["frames"][h] = (fr, ft)
    return out


def base_test_sha() -> set:
    """{(h, sha)} ряда теста K11.Jl15 из готовых файлов `POD/K11`: повтор базовой — без новой информации."""
    return {(str(h), CD.series_sha(pd.read_parquet(S.POD_REF / f"K11.Jl15.T2019_h{h}.parquet"))) for h in S.HORIZONS}


def store_series(n: int, c: S.Kl, num: dict) -> None:
    S.out(n).mkdir(parents=True, exist_ok=True)
    for h, (fr, ft) in num["frames"].items():
        fr.to_parquet(S.series_path(c, h, "full", n), index=False)
        ft.to_parquet(S.test_path(c, h, n), index=False)
