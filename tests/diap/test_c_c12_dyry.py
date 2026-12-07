"""Ц17и: два теста на мутации П16, которые прежние тесты не ловили (P16_VERDIKT.md п. 4; DOP5 разделы 2 и 4).
1. c_otbor_bumag.dopusk: начало окна `side="right"` вместо "left" — день на левой границе окна должен входить в сумму.
2. c_signaly._razreshen_vhod: объём блока не подключён к `filtr_obem` при tf_sobytij = "M30" (сквозь настоящую `sobytiya`).
Мутации — подмена текста модуля в памяти; рабочий код не меняется.
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

SK = os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, SK)
import c_otbor_bumag as OB  # noqa: E402
import c_signaly as SG  # noqa: E402


def _mutant(imya, staroe, novoe):
    src = (Path(SK) / f"{imya}.py").read_text(encoding="utf-8")
    assert src.count(staroe) == 1
    m = types.ModuleType(imya + "_mut")
    exec(compile(src.replace(staroe, novoe), imya + "_mut", "exec"), m.__dict__)
    return m


# ---- 1. левая граница окна отбора ----
K = pd.date_range("2020-01-01", "2021-12-31", freq="D")


def _otbor(M):
    """P0 = 01.04.2021, okno 3 мес. → A = 01.01.2021. Бумага A: +5 ровно в день A, −1 внутри окна: S = 4 > 0 (допущена)."""
    net = pd.DataFrame(0.0, index=K, columns=["A", "B"])
    net.loc["2021-01-01", "A"] = 5.0
    net.loc["2021-02-01", "A"] = -1.0
    ob = {"shag": "kvartal", "okno_mes": 3, "min_mes": 6, "porog": 0.0}
    maska, tab = M.dopusk(net, K, ob)
    t = tab[tab["period_s"] == pd.Timestamp("2021-04-01")].set_index("ticker")
    return float(t.loc["A", "summa"]), bool(maska.loc["2021-04-15", "A"]), bool(maska.loc["2021-04-15", "B"])


def test_pervyj_den_okna_vhodit_v_summu():
    assert _otbor(OB) == (4.0, True, False)


def test_mutaciya_okno_right_lovitsya():
    m = _mutant("c_otbor_bumag", "a, side=\"left\")]", "a, side=\"right\")]")
    assert _otbor(m) != (4.0, True, False)
    assert _otbor(m)[0] == -1.0


# ---- 2. объём блока при M30 сквозь sobytiya ----
def _bary(v6, v7, v8):
    """10:00 … 12:00, close = 100 (W = 100, ATR = 2, otskok); на 11:20 (i = 8) close = 97 — вход в зону, до того зоны не было;
    предыдущее закрытие (10:50) вне зоны. Объёмы бара 11:00, 11:10, 11:20 — v6, v7, v8; прочие 1."""
    t = pd.date_range("2021-03-01 10:00", periods=13, freq="10min")
    c = np.full(13, 100.0)
    c[8] = 97.0
    v = np.ones(13)
    v[6:9] = (v6, v7, v8)
    return pd.DataFrame({"vremya": t, "open": 100.0, "high": 101.0, "low": 96.0, "close": c, "volume": v,
                         "atr": 2.0, "vwap_den": 100.0, "obem_sr": 1.0})


OP = {"strategiya": "S6", "tf": "M10", "tf_sobytij": "M30", "rezhim": "otskok", "filtr_obem": 1.0, "otkl_atr": 1.0, "vwap": "den"}


def _sobytie(M, b):
    return int(M.sobytiya(b, OP)["napr"][8])


def test_filtr_obema_bloka_skvoz_sobytiya():
    # порог блока k·3·obem_sr = 3: сумма 3.0 проходит, 2.0 — нет; последний бар 1.0 сам 10-минутный порог (1.0) проходит
    assert _sobytie(SG, _bary(1.0, 1.0, 1.0)) == 1
    nizkij = _bary(0.5, 0.5, 1.0)
    assert nizkij["volume"][8] >= OP["filtr_obem"] * nizkij["obem_sr"][8]
    assert _sobytie(SG, nizkij) == 0


def test_mutaciya_obem_bloka_ne_podklyuchen_lovitsya():
    m = _mutant("c_signaly", "and op.get(\"tf_sobytij\") == \"M30\":", "and False:")
    assert _sobytie(m, _bary(1.0, 1.0, 1.0)) == 1
    assert _sobytie(m, _bary(0.5, 0.5, 1.0)) == 1  # мутант пропускает событие с объёмом блока ниже порога
