"""HARJ-ITOG2, блок 11: контроль пакета базовой против записей `CENTR/` (только чтение). Шесть чисел и D — против `CENTR/K14/STUPENI.csv` (запись CENTR хранит шесть знаков: допуск 5.1e-7, D — 1e-4 %);
период до 03.02.2026 и январь–февраль 2026 — против `CENTR/K14/PERIOD_B.csv` (полная точность, 1e-9); суммы рядов (`sha_full_h*`, `sha_test2019_h*`) и число замен — точно; счётчики `CENTR/SCHET.json` (4650 / 4527) — только сообщаются."""
from __future__ import annotations

from . import i2_spec as S, i2_vers_info as VI, i2_versiya_tekst as VX

H = S.HORIZONS
TOL_ROUNDED, TOL_D, TOL_B = 5.1e-7, 1e-4, 1e-9


def _cmp(got: float, want: float, tol: float) -> dict:
    return {"расчёт": float(got), "CENTR": float(want), "ok": bool(abs(got - want) <= tol)}


def kontrol(Z: dict, Z26: dict, tabs: dict, V: dict) -> dict:
    """{'числа', 'период_B', 'суммы_рядов', 'замены', 'строки_сравнения', 'счётчики', 'ok'}; нет записи клетки в `CENTR/K14` — ok = False."""
    st, pb = VI.stupeni(VI.BASE), VI.period_b(VI.BASE)
    if st is None or pb is None:
        return {"ok": False, "причина": "нет записи K14 в CENTR/K14/STUPENI.csv или PERIOD_B.csv"}
    c = tabs["PERIOD_CHISLA.csv"]
    full, test = c[c["число"] == "full"].set_index("h"), c[c["число"] == "тест 2019"].set_index("h")
    d = tabs["PERIOD_D.csv"].set_index("чтение_период")
    num = {f"full_h{h}": _cmp(full.loc[h, "до_2025"], st[f"full_h{h}"], TOL_ROUNDED) for h in H}
    num |= {f"test2019_h{h}": _cmp(test.loc[h, "до_2025"], st[f"test2019_h{h}"], TOL_ROUNDED) for h in H}
    num |= {f"full_B_h{h}": _cmp(full.loc[h, "чтение_Б"], st[f"full_B_h{h}"], TOL_ROUNDED) for h in H}
    num |= {"D_%": _cmp(d.loc["чтение А, до 2025", "D_%"], st["D_%"], TOL_D), "D_B_%": _cmp(d.loc["чтение Б (оба периода)", "D_%"], st["D_B_%"], TOL_D)}
    g = tabs["PERIOD_GODA.csv"]
    row = lambda h: pb[pb["h"] == h].iloc[0]  # noqa: E731
    per = {f"m17_2017_03022026_h{h}": _cmp(full.loc[h, "до_03.02.2026"], row(h)["m17_2017_03022026"], TOL_B) for h in H}
    per |= {f"m17_yanvar_fevral_2026_h{h}": _cmp(g[(g["h"] == h) & (g["строка"] == "янв–фев 2026")]["М17"].iloc[0], row(h)["m17_yanvar_fevral_2026"], TOL_B) for h in H}
    per |= {f"strok_2026_h{h}": _cmp(len(Z26[h]), row(h)["strok_2026"], 0) for h in H}
    sha = {f"{k}_h{h}": {"расчёт": VX.series_sha(Z[(key, h)]), "CENTR": st[f"sha_{k}_h{h}"]} for k, key in (("full", "full"), ("test2019", "test")) for h in H}
    rep = {f"zameny_full_h{h}": {"расчёт": int(Z[("full", h)]["repl"].sum()), "CENTR": int(st[f"zameny_full_h{h}"])} for h in H}
    for v in list(sha.values()) + list(rep.values()):
        v["ok"] = v["расчёт"] == v["CENTR"]
    cnt = VI.counters()
    ok = all(x["ok"] for p in (num, per, sha, rep) for x in p.values()) and all(v["ctl"]["ok"] for v in V.values())
    return {"числа": num, "период_B": per, "суммы_рядов": sha, "замены": rep, "строки_сравнения": {k: bool(v["ctl"]["ok"]) for k, v in V.items()},
            "счётчики": {"просмотров_full": cnt.get("full"), "актов_теста_2019": cnt.get("t2019"), "кругов": cnt.get("rounds")}, "ok": bool(ok)}
