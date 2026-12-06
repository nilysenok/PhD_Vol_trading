"""M8b: «что это значит» — только факты из таблиц, без оценочных слов: где воспроизводятся напечатанные показатели, чему равны
числа при отборе только по прошлому, среднее по сетке, разведка на годах до теста. Решение о тексте диссертации отчёт не принимает."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_fakty as K  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

FRAZA_VLADELCA = "В текст пока ничего не вносим."


def tsitata_resheniya(ctx):
    """Слова владельца о тексте диссертации — строка из журнала (запись Д-008); нет в журнале — None."""
    lines = ctx.zhurnal()
    return FRAZA_VLADELCA if lines and any(f"«{FRAZA_VLADELCA}" in x for x in lines) else None


def _granica(ctx, nachalo, s):
    rows = ctx.csv("m_granicy_ryadom.csv") or []
    return next((r for r in rows if r["strategiya"] == s and r["stroka"].startswith(nachalo)), None)


def _po_strategiyam(f):
    return "; ".join(f(s) for s in C.STRATEGII)


def vosproizvedenie(ctx):
    """Напечатанные показатели воспроизводятся при окне отбора, включающем оцениваемый год (`m_granicy_ryadom.csv`)."""
    g = {s: _granica(ctx, "как в диссертации", s) for s in C.STRATEGII}
    if not all(g.values()):
        return f"напечатанные показатели при окне отбора, включающем год: {ESHCHE} (нет строк в `tables/m_granicy_ryadom.csv`)"
    return ("напечатанные показатели воспроизводятся при окне отбора, включающем оцениваемый год: "
            + _po_strategiyam(lambda s: f"{s} — Шарп {F.fmt(g[s]['sharpe_ew'], 3)}, мера {F.pct(g[s]['mera_strategii'])}"))


def chestnyj_sejchas(ctx):
    """«Честный сейчас» (окно строго до года) по стратегиям: Шарп и мера стратегии (`m_pustye_yachejki.csv`)."""
    pust = {r["strategiya"]: r for r in ctx.csv("m_pustye_yachejki.csv") or []}
    cel = C.celi(ctx)
    return _po_strategiyam(lambda s: f"{s} — " + (f"Шарп {F.fmt(pust[s]['sharpe_ew'], 3)}, мера {F.pct(max(C.otklonenie(C.D(pust[s][q]), cel[(s, q)]) for q in C.POKAZ))}" if s in pust else ESHCHE))


def tolko_proshloe(ctx):
    """Числа при отборе только по прошлому: «честный сейчас», лучший по мере, выбранный по 2018–2021, «по существу»."""
    vs = C.varianty(ctx)
    p, vyb, ps = P.para(vs), P.vybor_po_validacii(ctx), K.po_sushchestvu(ctx)
    ch = chestnyj_sejchas(ctx)
    lu =_po_strategiyam(lambda s: f"{s} — {F.pct(p[s]['mera'])}" if p else f"{s} — {ESHCHE}")
    vy = _po_strategiyam(lambda s: f"{s} — {F.pct(vyb[s]['mera'])}" if vyb and vyb[s] else f"{s} — {ESHCHE}")
    ex = _po_strategiyam(lambda s: f"{s} — {F.pct(ps[s]['luchshij']['mera'])}" if ps[s]["luchshij"] else f"{s} — вариантов нет")
    return ("при отборе только по прошлому: «честный сейчас» (окно строго до года) — " + ch + "; лучший по мере — " + lu
            + "; выбранный по 2018–2021 — " + vy + "; лучший «по существу» (экспозиция не меньше половины цели) — " + ex)


def srednee_po_setke(ctx):
    g = {s: _granica(ctx, "нижняя граница", s) for s in C.STRATEGII}
    if not all(g.values()):
        return f"среднее по сетке: {ESHCHE}"
    return "среднее по всей сетке (случайный выбор конфигурации): " + _po_strategiyam(
        lambda s: f"{s} — Шарп {F.fmt(g[s]['sharpe_ew'], 3)}, доходность {F.fmt(g[s]['dohodnost_pct'], 2)} % годовых")


def razvedka_tekst(ctx):
    """Разведка на годах до теста (2018–2021): число способов, лучший Шарп и — при экспозиции уровня цели — лучший Шарп."""
    rz = C.razvedka(ctx)
    if not rz:
        return f"разведка на годах до теста: {ESHCHE} (нет `razvedka_do_testa.csv`)"
    chasti = []
    for s in C.STRATEGII:
        r = rz[s]
        if not r:
            continue
        x = f"{s} — {F.fmt(r['sposobov_prosmotreno'], 0)} способов" + (f" ({F.fmt(r['razlichnyh'], 0)} различных по результату)" if r.get("razlichnyh") else "")
        if r.get("luchshij_sharp_pri_ekspozicii"):
            x += (f", при экспозиции не меньше {F.fmt(r['porog_ekspozicii_pct'], 1)} % (уровень цели на годах до теста) лучший Шарп "
                  f"{F.fmt(r['luchshij_sharp_pri_ekspozicii'], 3)}")
        chasti.append(x)
    return "разведка на годах до теста (2018–2021) просмотрела: " + "; ".join(chasti)


def chto_znachit(ctx):
    """Список фактов (строки без номера); последняя — слова владельца о тексте диссертации, если они есть в журнале."""
    t = [vosproizvedenie(ctx), tolko_proshloe(ctx), srednee_po_setke(ctx), razvedka_tekst(ctx)]
    q = tsitata_resheniya(ctx)
    t.append("что идёт в текст диссертации, отчёт не решает" + (f" (решение владельца, Д-008: «{q}»)" if q else ""))
    return t
