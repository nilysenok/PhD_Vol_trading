"""L7: ряды ставки для оценки вариантов; сборка ОСНОВНОГО ряда (Д-008). Определения рядов — в a_obshchee (одни на L6 и L7).

Основной ряд — ключевая ставка по датам вступления в силу, файл `docs/plany/diap/stavka_klyuchevaya.csv`; по умолчанию его используют
все расчёты L6 и L7 на всём периоде (03.01.2022 — 03.02.2026). Справочный ряд диссертации — `stavka_dissertacii` (до 30.12.2025 как в
печати, дальше основной). `--stavka <файл>` заменяет основной ряд; строки файла после 03.02.2026 — отказ.

    python3 scripts/diap/l7_stavka.py [--bez-popravok] [--check]    — собрать (или сверить) `stavka_klyuchevaya.csv`
Сборка: ряд владельца `fastbt/rates/key_rate_cbr_vladelec.csv` (до его последней даты) + файл 2025–2026 (после неё, не позже 03.02.2026) +
поправки по первоисточнику (`issledovaniya/2026-12-04_klyuchevaya_stavka_fevral_2022.csv`): шаг добавляется, если такой даты вступления
нет; дата есть, а значение другое — отказ (противоречие источников не решается молча). Коды: 0 — OK; 1 — расхождение (--check); 2 — отказ.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402,F401  (тест берёт S.Y.load_rf_stored)
from a_obshchee import (F_STAVKA, F_STAVKA_OSN, LAST, Otkaz, chitat_stavku, hashi_stavki,  # noqa: E402,F401
                        proverit_pokrytie, stavka_dissertacii, stavka_rascheta as stavka)
from a_obshchee import F_STAVKA as STAVKA_HVOST  # noqa: E402,F401

F_VLADELEC = Y.RATE_VLADELEC
F_POPRAVKI = Y.ROOT / "docs/plany/diap/issledovaniya/2026-12-04_klyuchevaya_stavka_fevral_2022.csv"
KOLONKI = ["data_vstupleniya", "stavka_pct", "istochnik"]
TOL = 1e-9


def stavka_dis(dni):
    """Справочный ряд диссертации для дат `dni`; не покрывает — отказ (Otkaz)."""
    ryad = stavka_dissertacii()
    proverit_pokrytie(ryad, dni, "ряд диссертации")
    return ryad


def _put(p):
    p = Path(p)
    return str(p.relative_to(Y.ROOT)) if p.is_relative_to(Y.ROOT) else p.name


def _shagi(path, istochnik):
    f = pd.read_csv(path, comment="#")
    return pd.DataFrame({"data_vstupleniya": pd.to_datetime(f["data_vstupleniya"]), "stavka_pct": f["stavka_pct"].astype(float),
                         "istochnik": istochnik(f)})


def _soglasovat_dva(vladelec, vtoroj):
    """На общих датах (до последней даты ряда владельца) дневные ряды двух файлов равны; иначе Otkaz."""
    a, b = (chitat_stavku(p)[0] * 100 for p in (vladelec, vtoroj))
    konec = pd.to_datetime(pd.read_csv(vladelec, comment="#")["data_vstupleniya"]).max()
    obsh = b.index.intersection(a.index)
    obsh = obsh[obsh <= konec]
    razn = (a[obsh] - b[obsh]).abs()
    if not len(obsh) or (razn > TOL).any():
        raise Otkaz(f"ставка: {Path(vladelec).name} и {Path(vtoroj).name}: нет общих дат или значения расходятся "
                    f"(первая {razn[razn > TOL].index[0].date() if (razn > TOL).any() else '—'}) — сборка отказана")
    return konec


def sobrat(vladelec=F_VLADELEC, vtoroj=F_STAVKA, popravki=F_POPRAVKI):
    """Шаги основного ряда: DataFrame [data_vstupleniya, stavka_pct, istochnik]. popravki=None — без поправок первоисточника."""
    konec = _soglasovat_dva(vladelec, vtoroj)
    a = _shagi(vladelec, lambda f: f"ряд владельца, {_put(vladelec)}")
    b = _shagi(vtoroj, lambda f: f"файл 2025–2026, {_put(vtoroj)}")
    shagi = pd.concat([a[a["data_vstupleniya"] <= LAST], b[(b["data_vstupleniya"] > konec) & (b["data_vstupleniya"] <= LAST)]])
    if popravki is not None:
        p = _shagi(popravki, lambda f: [f"первоисточник cbr.ru, решение {r.data_resheniya}: {r.source_url.split(' ; ')[0]}"
                                        for r in f.itertuples()])
        for r in p[p["data_vstupleniya"] <= LAST].itertuples():
            est = shagi[shagi["data_vstupleniya"] == r.data_vstupleniya]
            if len(est) and abs(float(est["stavka_pct"].iloc[0]) - r.stavka_pct) > TOL:
                raise Otkaz(f"ставка: {r.data_vstupleniya.date()}: {est['istochnik'].iloc[0]} — {est['stavka_pct'].iloc[0]} %, "
                            f"{r.istochnik} — {r.stavka_pct} %: источники противоречат, сборка отказана")
            if not len(est):
                shagi = pd.concat([shagi, pd.DataFrame([r._asdict()]).drop(columns="Index")])
    shagi = shagi.sort_values("data_vstupleniya").reset_index(drop=True)
    if shagi["data_vstupleniya"].duplicated().any():
        raise Otkaz("ставка: в собранном ряду повторяется дата вступления — сборка отказана")
    return shagi


def tekst(shagi):
    """Текст файла: даты ISO, ставка в процентах с двумя знаками."""
    f = shagi.assign(data_vstupleniya=shagi["data_vstupleniya"].dt.strftime("%Y-%m-%d"), stavka_pct=shagi["stavka_pct"].map("{:.2f}".format))
    return f[KOLONKI].to_csv(index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bez-popravok", action="store_true", help="собрать без файла поправок первоисточника (отступление, в отчёт)")
    ap.add_argument("--check", action="store_true", help="пересобрать в памяти и сверить с файлом; ничего не писать")
    a = ap.parse_args(argv)
    try:
        if not a.bez_popravok and not F_POPRAVKI.is_file():
            raise Otkaz(f"нет файла поправок {F_POPRAVKI} (--bez-popravok — собрать без него)")
        t = tekst(sobrat(popravki=None if a.bez_popravok else F_POPRAVKI))
    except (Otkaz, OSError, KeyError) as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    if a.check:
        ok = F_STAVKA_OSN.is_file() and F_STAVKA_OSN.read_text(encoding="utf-8") == t
        print("OK" if ok else "РАСХОЖДЕНИЕ: stavka_klyuchevaya.csv не совпал с пересборкой")
        return 0 if ok else 1
    F_STAVKA_OSN.write_text(t, encoding="utf-8")
    print(f"записан {F_STAVKA_OSN}: {t.count(chr(10)) - 1} шагов")
    return 0


if __name__ == "__main__":
    sys.exit(main())
