"""M9b: оговорка к строке «Шарп S5 при весах, обратных волатильности» (замечание аналитиков круга 4, `krugi/ch4_chisla.md` № 1,
`ch4_rychagi.md` раздел 3). Строка остаётся (слова владельца: «для S5: равные веса по 17 бумагам вместо весов, обратных
волатильности»), рядом — факты: вес бумаги = 1 / max(σ, 1e-10) (`l2_vesa.py:13`); бумага, на которой вариант до года не торговал,
получает почти весь вес года; наибольшая по годам доля веса на бумагах без сделок (столбец `obr_vol_ves_bez_sdelok_pct` таблиц
вариантов; нет столбца — «ещё не посчитано»); факты разведки на 2018–2021 — из `razvedka_do_testa.csv` (источник проверяется)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

MEHANIKA = "прирост Шарпа при этих весах — механика схемы, а не свойство отбора; мера считается при равных весах"
STOLBEC = "obr_vol_ves_bez_sdelok_pct"


def dolya_vesa(v):
    """Наибольшая по годам доля веса на бумагах без сделок (% — строкой) для варианта v; нет варианта или столбца — «ещё не посчитано»."""
    if v is None or v.get("ves_bez_sdelok") is None:
        return ESHCHE
    return F.fmt(v["ves_bez_sdelok"], 1, pct=True)


def dolya_chestnogo(ctx):
    """Та же доля у «честного сейчас» (2023–2025) — строка-факт разведки круга 4 (источник проверяется); нет строки — «ещё не посчитано»."""
    r = C.razvedka_fakt(ctx, "S5", "ves_chestnyj_sejchas")
    return F.pct(C.D(r["chislo_a"])) if r else ESHCHE


def stroka_tablicy(ctx, p, vyb):
    """Строка таблицы владельца: доля веса на бумагах без сделок (S5) рядом с Шарпом при обратных весах; у S6 веса равные."""
    return ["наибольшая по годам доля веса на бумагах без сделок, S5 (при весах, обратных волатильности)", "—", dolya_chestnogo(ctx),
            dolya_vesa(p["S5"] if p else None), dolya_vesa(vyb["S5"] if vyb else None)]


def _fakty_razvedki(ctx):
    """Факты разведки на 2018–2021 о весах: перестановка весов по бумагам; при экспозиции уровня цели Шарп выше нуля у k из n способов."""
    a, b = C.razvedka_fakt(ctx, "S5", "ves_perestanovka"), C.razvedka_fakt(ctx, "S5", "ves_1_iz_636")
    t1 = (f"на 2018–2021 случайная перестановка тех же весов по бумагам даёт прирост Шарпа у {F.fmt(a['chislo_a'], 1)} % способов против "
          f"{F.fmt(a['chislo_b'], 0)} % у схемы" if a else f"перестановка весов на 2018–2021: {ESHCHE}")
    t2 = (f"при экспозиции уровня цели Шарп выше нуля у {F.fmt(b['chislo_a'], 0)} из {F.fmt(b['sposobov_prosmotreno'], 0)} способов, "
          "и он дан годом с равными весами" if b else f"при экспозиции уровня цели: {ESHCHE}")
    return t1 + "; " + t2


def ogovorka(ctx):
    """Одна строка оговорки (без маркера списка): механика весов, доля веса у трёх вариантов, факты разведки, вывод."""
    vs = C.varianty(ctx)
    p, vyb = P.para(vs), P.vybor_po_validacii(ctx)
    v5 = p["S5"] if p else None
    y5 = vyb["S5"] if vyb else None
    kto = [f"«честный сейчас» {dolya_chestnogo(ctx)}"]
    kto += [f"{n} ({F.metka(v)}) {dolya_vesa(v)}" for n, v in (("лучший по мере", v5), ("выбран по 2018–2021", y5)) if v]
    return ("Оговорка к весам: при этой схеме вес бумаги = 1 / max(σ, 1e-10) (`scripts/diap/l2_vesa.py:13`), поэтому бумага, на которой "
            "вариант до года не торговал, получает почти весь вес года. Наибольшая по годам доля веса на бумагах без сделок: "
            + "; ".join(kto) + f" (столбец {STOLBEC} таблиц вариантов; нет столбца — {ESHCHE}). Разведка на 2018–2021 (`razvedka_do_testa.csv`): "
            + _fakty_razvedki(ctx) + ". Вывод: " + MEHANIKA + ".")


def stroka_rychaga(ctx):
    """Строка рычага «равные веса» в разделе 5: мера при равных весах; обратные веса рычагом не берутся (оговорка — раздел 0, п. 8)."""
    return ("мера считается при равных весах по 17 бумагам; Шарп S5 при весах, обратных волатильности, рычагом не берётся: "
            + MEHANIKA + " (оговорка — раздел 0, п. 8). Другие схемы весов не вводились (раздел 11).")
