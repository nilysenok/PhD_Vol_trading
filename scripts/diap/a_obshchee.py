"""A: общие определения L6 и L7 — по одному разу (Д7): портфели stage5b (веса по данным до 1 января года, пропуск = 0, делитель — число
бумаг; для L2 — l2_vesa.portfolio_weighted), ряд ставки (доля годовых, ступенчатая, покрывает период, без bfill), SHA-256, защита дат,
напечатанное A. Отказ — `Otkaz`: ловится и как OtkazVhoda (код 2 в L7), и как ValueError (код 2 в L6).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_vesa as V  # noqa: E402
import l2_yadro as Y  # noqa: E402
import l3_proverka as pr  # noqa: E402
from l3_proverka import sha256  # noqa: E402,F401  (одно определение — в l3_proverka; здесь точка входа L6/L7)

LAST = Y.LAST  # 03.02.2026
START = pd.Timestamp("2022-01-03")
P1_END = pd.Timestamp("2025-12-30")  # конец периода 1: последняя дата wf_positions_A (источник печати); одна константа на L6 и L7
HVOST_GOD = 2026  # год хвоста: движок V4, в L4/печати его нет
HVOST_NACHALO, HVOST_DAT = pd.Timestamp("2026-01-05"), 27  # первая торговая дата после 30.12.2025; число торговых дат ряда, не календарных
YEARS = [2022, 2023, 2024, 2025, HVOST_GOD]  # Y.OOS_YEARS с 2026: хвост в L2 отбрасывается
SHEMA_PECHATI = {"S5": "W2_InvVol", "S6": "W1_EW"}
VES_MIN, ZNAKOV_CSV = 1e-6, 6  # вес выше VES_MIN — «бумага с весом»; знаков после запятой в таблицах l6_*, l7_*
F_MSP_POS = Y.STR / "msp/msp_positions.parquet"
F_STAVKA = Y.ROOT / "docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv"
F_STAVKA_OSN = Y.ROOT / "docs/plany/diap/stavka_klyuchevaya.csv"  # основной ряд: ключевая по датам вступления (Д-008)
F_NAPECHATANO = Y.ROOT / "docs/plany/diap/napechatano_A.csv"  # единственное место напечатанных чисел A (слова владельца, Д-006)
STOLBCY_DATY, STOLBCY_STAVKI = ("data_vstupleniya", "date", "data"), ("stavka_pct", "stavka", "rate", "key_rate")  # проценты годовых


class Otkaz(pr.OtkazVhoda, ValueError):
    """Вход не принят: даты после границы, ставка не покрывает период, файл не читается."""


def proverit_daty(d, imya):
    """Вход с датой позже 03.02.2026 — отказ, а не молчаливая обрезка (дата бывает столбцом или индексом)."""
    dates = d["date"] if "date" in d.columns else d.index
    if len(d) and pd.Timestamp(dates.max()) > LAST:
        raise Otkaz(f"{imya}: есть даты после {LAST.date()} (макс. {pd.Timestamp(dates.max()).date()}) — расчёт отказан; "
                    "отложенная выборка не открывается")
    return d


def chitat(path, columns=None, extra=None):
    """Чтение parquet. Файл со строкой позже LAST отвергается целиком (строки считает pyarrow по фильтру, не загружая их)."""
    pozdnih = ds.dataset(str(path), format="parquet").count_rows(filter=ds.field("date") > LAST.to_pydatetime())
    if pozdnih:
        raise Otkaz(f"{Path(path).name}: {pozdnih} строк с датой после {LAST.date()} — расчёт отказан")
    flt = [("date", "<=", LAST)] + (extra or [])
    return proverit_daty(pd.read_parquet(path, columns=columns, filters=flt), Path(path).name)


def _maska_goda(idx, y):
    return (idx >= pd.Timestamp(f"{y}-01-01")) & (idx < pd.Timestamp(f"{y + 1}-01-01"))


def _vesa_goda(net, y, shema):
    """Веса года y по данным до 1 января года (меньше 30 строк обучения — равные); массив по колонкам net."""
    train = net[net.index < pd.Timestamp(f"{y}-01-01")]
    with np.errstate(all="ignore"):
        return np.ones(net.shape[1]) / net.shape[1] if len(train) < 30 else V.weights(train)[shema]


def vesa_po_godam(d, shema, years=YEARS, comm=Y.COMM):
    """{год: Series весов по бумагам} — те же веса, что в portfel_vesa (для таблицы «кто в портфеле торгует»)."""
    proverit_daty(d, "позиции (vesa_po_godam)")
    net, _ = V.wide_net(d, comm)
    return {y: pd.Series(_vesa_goda(net, y, shema), index=net.columns) for y in years if _maska_goda(net.index, y).any()}


def portfel_vesa(d, rf, shema, years=YEARS, comm=Y.COMM):
    """Портфель stage5b: веса года — по данным до 1 января (2022 — равные); пропуск = 0, делитель — число бумаг в `d` (17; без одной — 16)."""
    proverit_daty(d, "позиции (portfel_vesa)")
    net, ap = V.wide_net(d, comm)
    chunks = []
    for y in years:
        m = _maska_goda(net.index, y)
        if not m.any():
            continue
        w = _vesa_goda(net, y, shema)
        with np.errstate(all="ignore"):  # ложные флаги FP в matmul (numpy + Accelerate, macOS): глушим адресно, итог — на конечность
            r, e = net[m].values @ w, ap[m].values @ w
        if not (np.isfinite(r).all() and np.isfinite(e).all()):
            raise ValueError(f"портфель {y}: нечисловые значения в произведении весов на доходности")
        chunks.append(pd.DataFrame({"portfolio_return": r, "portfolio_exposure": e}, index=net.index[m]))
    return Y.finish(pd.concat(chunks).sort_index().assign(turnover=0.0), rf)


def portfel_pechat(st, d, rf, years=YEARS):
    """Схема печати (stage5b, perstrat_results.csv): S5 — W2_InvVol, S6 — W1_EW (пропуск = 0, делитель 17)."""
    return portfel_vesa(d, rf, SHEMA_PECHATI[st], years)


def portfel_ravnye(d, rf, years=YEARS):
    """«Равные веса» — одно определение на L6 и L7 (Д7): W1_EW, пропуск = 0, делитель — число бумаг в `d` (17; без одной — 16); не stage5."""
    return portfel_vesa(d, rf, "W1_EW", years)


def proverit_pokrytie(ryad, dni, imya):
    """Ряд обязан покрывать каждый день расчёта `dni`; ставка до начала файла не определена — отказ, не bfill."""
    nachalo = pd.Timestamp(dni.min())
    if ryad.index.min() > nachalo:
        raise Otkaz(f"ставка: {imya}: ряд начинается {ryad.index.min().date()}, период расчёта — с {nachalo.date()}; "
                    "ряд не покрывает период, заполнение назад не делается — расчёт отказан")
    if ryad.reindex(dni).isna().any():
        raise Otkaz(f"ставка: {imya} не покрывает все даты расчёта — расчёт отказан")


def chitat_stavku(path, dni=None, pozdnie_otkaz=False):
    """(дневной ряд — доля годовых до 03.02.2026; число строк файла позже границы). csv/parquet, проценты. Строки позже границы
    не применяются (справочник дат вступления), с `pozdnie_otkaz` — отказ. `dni` — даты расчёта, ряд обязан их покрывать (None — нет)."""
    p = Path(path)
    try:
        f = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, comment="#")
    except (OSError, ValueError) as e:
        raise Otkaz(f"ставка: файл {p} не читается ({type(e).__name__})") from e
    f = f.reset_index() if f.index.name else f
    dc = next((c for c in STOLBCY_DATY if c in f.columns), None)
    rc = next((c for c in STOLBCY_STAVKI if c in f.columns), None)
    if dc is None or rc is None:
        raise Otkaz(f"ставка: в {p.name} нет столбцов даты {STOLBCY_DATY} и ставки {STOLBCY_STAVKI}")
    if f[rc].isna().any() or f[dc].isna().any():
        raise Otkaz(f"ставка: в {p.name} есть пустые значения")
    s = pd.Series(f[rc].astype(float).values / 100.0, index=pd.to_datetime(f[dc])).sort_index()
    pozdnie = int((s.index > LAST).sum())
    if pozdnie and pozdnie_otkaz:
        raise Otkaz(f"--stavka {p.name}: есть даты после {LAST.date()} (уберите строки позже границы) — расчёт отказан")
    s = s[s.index <= LAST]
    if s.empty:
        raise Otkaz(f"ставка: в {p.name} нет строк до {LAST.date()}")
    ryad = s.reindex(pd.date_range(s.index[0], LAST)).ffill()
    if dni is not None:
        proverit_pokrytie(ryad, dni, p.name)
    return ryad, pozdnie


def stavka_iz_faila(path):
    """L6 --stavka: файл заменяет ряд на всём периоде с START; позже границы или не с начала периода — отказ."""
    return chitat_stavku(path, pd.DatetimeIndex([START]), pozdnie_otkaz=True)[0]


def stavka_vstuplenie(path=F_STAVKA):
    """Календарь по датам вступления в силу: шаги позже LAST отбрасываются явно (stderr). Начало ряда не проверяется (хвост после печати)."""
    ryad, pozdnie = chitat_stavku(path)
    if pozdnie:
        print(f"ставка {Path(path).name}: {pozdnie} шагов позже {LAST.date()} не используются", file=sys.stderr)
    return ryad


def stavka_hranimaya():
    """rf_daily·365 из msp_positions.parquet (S5_A_inst) — ряд, по которому считалась печать."""
    m = chitat(F_MSP_POS, columns=["date", "rf_daily", "variant"])
    m = m if "date" in m.columns else m.rename_axis("date").reset_index()
    return (m[m["variant"] == "S5_A_inst"].set_index("date")["rf_daily"] * 365.0).sort_index()


def stavka_osnovnaya(dni=None):
    """ОСНОВНОЙ ряд (Д-008): ключевая ставка по датам вступления в силу, `stavka_klyuchevaya.csv` (собирает `l7_stavka.py`)."""
    return chitat_stavku(F_STAVKA_OSN, dni, pozdnie_otkaz=True)[0]


def stavka_dissertacii(osnovnoj=None):
    """СПРАВОЧНЫЙ ряд диссертации: как в печати до 30.12.2025 (последняя дата ряда печати), дальше — основной ряд (16 %)."""
    pechat, osn = stavka_hranimaya(), stavka_osnovnaya() if osnovnoj is None else osnovnoj
    return pd.concat([pechat, osn[osn.index > pechat.index.max()]])


stavka_umolchanie = stavka_osnovnaya  # ставка по умолчанию во всех расчётах L6 и L7 — основной ряд на всём периоде


def stavka_diagnostika(rf=None):
    """Диагностика: до 2025 — ряд `rf` (по умолчанию ряд печати); с 01.01.2025 — основной ряд (по датам вступления в силу)."""
    s, v = stavka_hranimaya() if rf is None else rf, stavka_osnovnaya()
    return pd.concat([s[s.index < "2025-01-01"], v[v.index >= "2025-01-01"]])


def stavka_rascheta(fajl, dni):
    """L7: (основной ряд ставки, строк файла позже границы) для дат `dni`: файл заменяет ряд; без файла — `stavka_klyuchevaya.csv`."""
    return chitat_stavku(fajl, dni) if fajl is not None else (stavka_osnovnaya(dni), 0)


def napechatano(path=F_NAPECHATANO):
    """{(стратегия, показатель): (число, знаков после запятой)} — 13 напечатанных чисел A; L6 читает их только отсюда."""
    f = pd.read_csv(path, dtype={"strategiya": str, "pokazatel": str})
    if len(f) != 13 or f.duplicated(["strategiya", "pokazatel"]).any():
        raise Otkaz(f"{Path(path).name}: нужно 13 разных строк (6 показателей × S5, S6 и корреляция), найдено {len(f)}")
    return {(r.strategiya, r.pokazatel): (float(r.znachenie), int(r.znakov_posle_zapyatoj)) for r in f.itertuples()}


def tekst_csv(df):
    """Текст таблицы l6_*/l7_*: числа — 6 знаков после запятой, округление один раз, из несокращённого значения."""
    return df.round(ZNAKOV_CSV).to_csv(index=False)


def hashi_stavki(fajl):
    """SHA-256 входов ставки для раздела оценки манифеста L7: основной ряд и ряд печати (справочный) — всегда; файл `--stavka` — если задан."""
    return {"stavka_osnovnaya_sha256": sha256(F_STAVKA_OSN), "stavka_p1_sha256": sha256(F_MSP_POS),
            **({"stavka_fajl_sha256": sha256(fajl)} if fajl is not None else {})}
