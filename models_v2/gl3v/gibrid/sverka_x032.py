"""Z10 (К10), часть 0 — сверка по записке XGBoost Г-002 (`zakrytie/ZAPISKA_GIBRIDU.md`, X-032): числа, sha256 файлов, побайтное равенство `XGB_BAZA_*` и `XGB_X026_*`, опора против панели.

`python3 -m models_v2.gl3v.gibrid.sverka_x032` — считает по файлам `ryady_x032` и пишет `docs/plany/gibrid/krug_7/SVERKA_X032.csv`.
`--check` — пересчитывает, сверяет с числами записки (до 6-го знака) и с записанной таблицей (ничего не пишет); rc 0 — всё совпало.
Прежние модули сверки (`chtenie`, `sverka_zapisok`, `zapiski` — записка RYADY.md, ряды `ryady_x026`) не меняются. Числа записки — дословно ниже (ZAPISKA_GIBRIDU.md, таблицы «Шесть чисел версии», «Опора без деревьев и версия», «Тест 2019», «Что дают деревья»).
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from . import chtenie as C, metr, puti, rasshir7 as R7, rasshir_ryady as R

ZAPISKA = puti.UP / "PhD_Vol_trading_gl3v_xgb/docs/plany/xgb/tik/zakrytie/ZAPISKA_GIBRIDU.md"
X026 = R.XB / "ryady_x026"
OUT = R7.OUT_T / "SVERKA_X032.csv"
H = (1, 5, 22)
TOL6 = 5e-7  # совпадение до 6-го знака: округление обоих чисел до 6 знаков


def _t(a, b, c):
    return dict(zip(H, (a, b, c)))


# число записки: (до 2025 А, до 03.02, взята) — «Шесть чисел версии»; т2019 от периода не зависит
VERSIYA_FULL, VERSIYA_DO0302 = _t(0.377919, 0.670719, 0.801046), _t(0.379806, 0.669070, 0.800816)
VERSIYA_T2019 = _t(0.269554, 0.379763, 0.430517)
# «Опора без деревьев и версия»: full, чтения А и Б
VERSIYA_B, OPORA_A, OPORA_B = _t(0.378051, 0.671226, 0.803130), _t(0.376777, 0.656525, 0.776789), _t(0.376910, 0.656993, 0.778562)
OPORA_T2019 = _t(0.279621, 0.386649, 0.444231)
# «Что дают деревья сверх опоры»: версия к опоре, %: full и 2019 (одна цифра после запятой)
DEREVYA_PCT = {"full": _t(0.3, 2.2, 3.1), "T2019": _t(-3.6, -1.8, -3.1)}


def chisla_zapiski() -> dict:
    """Ключ → число записки."""
    z = {}
    for h in H:
        z[f"версия h{h} full А до 2025"], z[f"версия h{h} full А до 03.02"], z[f"версия h{h} т2019"] = VERSIYA_FULL[h], VERSIYA_DO0302[h], VERSIYA_T2019[h]
        z[f"версия h{h} full Б"], z[f"опора h{h} full А"], z[f"опора h{h} full Б"] = VERSIYA_B[h], OPORA_A[h], OPORA_B[h]
        z[f"опора h{h} т2019"] = OPORA_T2019[h]
    return z


def _m17(f, chtenie="A") -> float:
    return C.m17_files(f, chtenie)


def _poteri(name: str) -> pd.DataFrame:
    return R.chitat(R7.X032 / f"{name}.parquet")


def fakty() -> dict:
    """Ключ → число по файлам `ryady_x032` (потери версии и опоры; строки 2026 года версии — готовые ячейки через `rasshir7.xgb_2026`)."""
    x26, out = R7.xgb_2026(), {}
    for h in H:
        vf, vt = _poteri(f"XGB_BAZA_POTERI_full_h{h}"), _poteri(f"XGB_BAZA_POTERI_T2019_h{h}")
        of, ot = _poteri(f"OPORA_LOGHAR_POTERI_full_h{h}"), _poteri(f"OPORA_LOGHAR_POTERI_T2019_h{h}")
        out[f"версия h{h} full А до 2025"], out[f"версия h{h} full Б"], out[f"версия h{h} т2019"] = _m17(vf), _m17(vf, "B"), _m17(vt)
        out[f"опора h{h} full А"], out[f"опора h{h} full Б"], out[f"опора h{h} т2019"] = _m17(of), _m17(of, "B"), _m17(ot)
        y = x26[h]
        y = y[y["rv"] > 0].assign(loss=lambda d: metr.qlike(d["f"], d["rv"]), v_m17=True)
        out[f"версия h{h} full А до 03.02"] = C.m17_period2(vf, y)
    return out


def sravnit(fk: dict, zp: dict) -> pd.DataFrame:
    """Таблица «число / записка / по файлам / |Δ| / совпало (до 6-го знака)»; ключи записки, которых нет в фактах, — не совпали."""
    rows = []
    for k, ozhid in zp.items():
        f = fk.get(k, float("nan"))
        rows.append(dict(razdel="chislo", chislo=k, zapiska=ozhid, po_failam=f, delta=abs(f - ozhid), sovpalo=bool(np.isfinite(f) and round(f, 6) == round(ozhid, 6))))
    return pd.DataFrame(rows)


def derevya(fk: dict) -> pd.DataFrame:
    """«Что дают деревья сверх опоры»: версия / опора − 1, %, одна цифра после запятой (в записке и p; p в таблицу не берётся — рецепт d_t записки не задан)."""
    rows = []
    for per, a, b in (("full", "full А до 2025", "full А"), ("T2019", "т2019", "т2019")):
        for h in H:
            v = 100 * (fk[f"версия h{h} {a}"] / fk[f"опора h{h} {b}"] - 1)
            e = DEREVYA_PCT[per][h]
            rows.append(dict(razdel="derevya_pct", chislo=f"деревья к опоре h{h} {per}, %", zapiska=e, po_failam=v, delta=abs(v - e), sovpalo=bool(round(v, 1) == e)))
    return pd.DataFrame(rows)


def zapiska_sha() -> dict:
    """Имя файла parquet → sha256 из записки (сумма записана двумя строками по 32 знака под именем файла)."""
    L, out, i = [x.strip() for x in ZAPISKA.read_text(encoding="utf-8").splitlines()], {}, 0
    while i < len(L):
        if re.fullmatch(r"[A-Za-z0-9_]+\.parquet", L[i]) and i + 2 < len(L) and re.fullmatch(r"[0-9a-f]{32}", L[i + 1]) and re.fullmatch(r"[0-9a-f]{32}", L[i + 2]):
            out[L[i]] = L[i + 1] + L[i + 2]
            i += 3
        else:
            i += 1
    return out


def sha_sravnenie(zs: dict | None = None, papka=R7.X032) -> pd.DataFrame:
    """sha256 файлов `ryady_x032` против записки; побайтное равенство `XGB_BAZA_*` и `XGB_X026_*` (sha256 обоих); `OPORA_LOGHAR.f` против `f_xgb_opora` панели."""
    zs, rows = zapiska_sha() if zs is None else zs, []
    for n, s in sorted(zs.items()):
        f = papka / n
        got = puti.sha256(f) if f.exists() else ""
        rows.append(dict(razdel="sha256", chislo=n, zapiska=s[:16], po_failam=got[:16], delta=0.0 if got == s else 1.0, sovpalo=got == s))
    for n in sorted(p.name for p in papka.glob("XGB_BAZA_*.parquet")):
        old = X026 / n.replace("XGB_BAZA_", "XGB_X026_")
        a, b = puti.sha256(papka / n), puti.sha256(old) if old.exists() else ""
        rows.append(dict(razdel="bajty_x026", chislo=f"{n} = {old.name}", zapiska=a[:16], po_failam=b[:16], delta=0.0 if a == b else 1.0, sovpalo=a == b))
    return pd.DataFrame(rows)


def opora_protiv_paneli() -> pd.DataFrame:
    """`OPORA_LOGHAR_*.f` против столбца `f_xgb_opora` панели `panel_r` (full и T2019, ключ ticker, date): макс. относительное отличие; число ключей."""
    rows = []
    for per in ("full", "T2019"):
        for h in H:
            nm = f"OPORA_LOGHAR_{'' if per == 'full' else 'T2019_'}h{h}"
            o = R.chitat(R7.X032 / f"{nm}.parquet")[["ticker", "date", "f"]]
            p = pd.read_parquet(R7.PANEL_R / f"PANEL_R_{per}_h{h}.parquet")[["ticker", "date", "f_xgb_opora"]]
            m = o.merge(p, on=["ticker", "date"], how="inner")
            rel = float(np.abs(m["f"] / m["f_xgb_opora"] - 1).max()) if len(m) else float("inf")
            rows.append(dict(razdel="opora_paneli", chislo=f"{nm}.f = panel f_xgb_opora ({len(m)} ключей из {len(o)})", zapiska=0.0, po_failam=rel, delta=rel, sovpalo=bool(len(m) == len(o) and rel < 1e-12)))
    return pd.DataFrame(rows)


def vse(fk: dict | None = None, zp: dict | None = None) -> pd.DataFrame:
    fk = fakty() if fk is None else fk
    return pd.concat([sravnit(fk, chisla_zapiski() if zp is None else zp), derevya(fk), sha_sravnenie(), opora_protiv_paneli()], ignore_index=True)


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    t = vse()
    ok = bool(t["sovpalo"].all())
    if check:
        old = pd.read_csv(OUT) if OUT.exists() else None
        zap = old is not None and len(old) == len(t) and (old["chislo"] == t["chislo"]).all() and (old["sovpalo"].astype(bool) == t["sovpalo"]).all() and np.allclose(old["delta"], t["delta"], atol=1e-9)
        print(f"SVERKA_X032.csv: {len(t)} строк — {'совпал' if zap else 'РАСХОДИТСЯ'}")
        ok &= bool(zap)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT, index=False, float_format="%.9f")
    for r, g in t.groupby("razdel", sort=False):
        print(f"{r}: строк {len(g)}, совпало {int(g['sovpalo'].sum())}")
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
