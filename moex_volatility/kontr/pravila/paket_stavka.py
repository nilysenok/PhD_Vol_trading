"""K32b (К-034): основной ряд ставки (ключевая по датам вступления) в пакете и своде, прежний ряд — рядом; счётчики поправки.
Только читает готовые csv и JSON каталога `pravila/`: `VOROTA_STAVKA.csv` (K32a; 44 открытия, оба ряда), `VOROTA_<id>.csv` (открытия № 45+ — оба ряда столбцами
`…_prezhnyaya_stavka`), `VOROTA_REESTR.csv`, `PROSMOTRY.csv`, `varianty/KARTOCHKA_N.json`, `OTCHET_22.md`. Ворота и цены не запускаются и не читаются."""
import json
import re
from pathlib import Path

import pandas as pd

ZAKR = "zakrytie_t"
PERIODY = {"osnovnoj": "osn", "2022_2025": "2022_2025", "2026_01_02": "2026_yanv_fevr"}   # имя среза ворот → период `VOROTA_STAVKA.csv`
PODMENA = {"osnovnoj", "2022_2025"}      # срезы, у которых есть мера и планка; остальным ставка не нужна (январь–февраль 2026: сделок нет)
KLYUCHI = ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "mera", "planka")
SUFFIKS = "_prezhnyaya_stavka"
USTOJ_VIDY = ("bez_bumagi", "sdvig", "butstrap", "para")   # `vid` строк `PROSMOTRY.csv`, которые не пересчёт ставки, а чтения открытого периода (K40: `para` — корреляция рядов пары)
DO_KRUGA_DSR = 22                                          # состояние поправки: круги 1–22 (`OTCHET_22.md`: V дневных Шарпов)
DOPUSK = 1e-9


class Ryady:
    """`VOROTA_STAVKA.csv`: Шарп, мера, планка на основном и прежнем ряде ставки по срезам и годам."""

    def __init__(self, kat):
        self.kat = Path(kat)
        p = self.kat / "VOROTA_STAVKA.csv"
        if not p.exists():
            raise FileNotFoundError(f"нет VOROTA_STAVKA.csv в {self.kat}: без него основной ряд ставки не взять")
        self.t = pd.read_csv(p)

    def est(self, vid):
        return bool((self.t["variant"] == vid).any())

    def stroka(self, vid, opredelenie, ispolnenie, period):
        """Одна строка (вариант, определение, исполнение, период); period — имя среза ворот или год."""
        t = self.t
        x = t[(t["variant"] == vid) & (t["opredelenie"] == opredelenie) & (t["ispolnenie"] == ispolnenie) & (t["period"] == PERIODY.get(period, str(period)))]
        if len(x) != 1:
            raise ValueError(f"VOROTA_STAVKA.csv: {vid} / {opredelenie} / {ispolnenie} / {period}: найдено строк {len(x)}, нужна одна")
        return x.iloc[0]


def opredelenie(bezdiv):
    return "bez_dividendov" if bezdiv else "s_dividendami"


def posle_smeny(ryady, vid):
    """Вариант открыт после смены ряда ставки — по содержимому: его нет в `VOROTA_STAVKA.csv`, и числа его `VOROTA_<id>.csv` (основные столбцы) уже на основном ряде.
    Открытые до смены (44) — в `VOROTA_STAVKA.csv`; основные столбцы их `VOROTA_<id>.csv` (и `SVOD_OTKRYTIJ.csv`) — прежний ряд."""
    return not ryady.est(vid)


def sharpe_vorota(ryady, vid, bezdiv=False):
    """(S1, S2, S1 прежн., S2 прежн.) на 2022–03.02.2026, закрытие t. Вариант из 44 — из `VOROTA_STAVKA.csv`; открытие № 45+ — из его `VOROTA_<id>.csv`."""
    if ryady.est(vid):
        s = ryady.stroka(vid, opredelenie(bezdiv), ZAKR, "osnovnoj")
    else:
        p = ryady.kat / f"VOROTA_{vid}{'_bezdiv' if bezdiv else ''}.csv"
        if not p.exists():
            raise FileNotFoundError(f"нет {p.name}: открытие {vid} не в VOROTA_STAVKA.csv и нет его файла ворот")
        t = pd.read_csv(p)
        x = t[(t["srez"] == "osnovnoj") & (t["ispolnenie"] == ZAKR)]
        if len(x) != 1 or f"S1_sharpe_izbytochnyj{SUFFIKS}" not in t.columns:
            raise ValueError(f"{p.name}: нет одной строки osnovnoj / {ZAKR} или нет столбцов прежнего ряда `{SUFFIKS}`")
        s = x.iloc[0]
    return (float(s["S1_sharpe_izbytochnyj"]), float(s["S2_sharpe_izbytochnyj"]),
            float(s[f"S1_sharpe_izbytochnyj{SUFFIKS}"]), float(s[f"S2_sharpe_izbytochnyj{SUFFIKS}"]))


def karty(kat, do_kruga=DO_KRUGA_DSR):
    """{номер круга: [id вариантов]} по `varianty/KARTOCHKA_N.json`, N ≤ do_kruga, по возрастанию."""
    out = {}
    for p in (Path(kat) / "varianty").glob("KARTOCHKA_*.json"):
        n = int(re.fullmatch(r"KARTOCHKA_(\d+)\.json", p.name)[1])
        if n <= do_kruga:
            out[n] = json.loads(p.read_text(encoding="utf-8"))["varianty"]
    return dict(sorted(out.items()))


def chislo_popytok(kat, do_kruga=DO_KRUGA_DSR):
    """Попытки на разработке: два исполнения на каждый вариант списков кругов ≤ do_kruga."""
    return 2 * sum(len(v) for v in karty(kat, do_kruga).values())


def otkrytye(kat, do_kruga=DO_KRUGA_DSR):
    """Открытые варианты из `VOROTA_REESTR.csv`, чей круг разработки (по спискам карточек) ≤ do_kruga; вариант вне списков — ошибка."""
    krug = {}
    for n, ids in karty(kat, 10 ** 6).items():
        for v in ids:
            krug.setdefault(v, n)
    out = []
    for v in pd.read_csv(Path(kat) / "VOROTA_REESTR.csv")["variant"].drop_duplicates():
        if v not in krug:
            raise ValueError(f"открытие {v} не найдено в списках KARTOCHKA_N.json")
        if krug[v] <= do_kruga:
            out.append(v)
    return out


def prosmotry(kat, vid):
    """Чтения устойчивости варианта на открытом периоде (`PROSMOTRY.csv`: bez_bumagi, sdvig, butstrap); `pereschet_stavki` — те же варианты, другая ставка, не в счёт."""
    t = pd.read_csv(Path(kat) / "PROSMOTRY.csv")
    return int(((t["variant"] == vid) & t["vid"].isin(USTOJ_VIDY)).sum())


def chislo_para(kat, vid):
    """K40: сколько строк `vid = para` у варианта в `PROSMOTRY.csv` (чтения корреляции пары; входят в `prosmotry`)."""
    t = pd.read_csv(Path(kat) / "PROSMOTRY.csv")
    return int(((t["variant"] == vid) & (t["vid"] == "para")).sum())


def n_popravki(otkrytij, chteniya):
    """N поправки на множественность: открытия + просмотры устойчивости (К-034, толкование п. 4)."""
    return otkrytij + chteniya


def dispersiya_iz_otcheta(kat, popytok, do_kruga=DO_KRUGA_DSR):
    """V дневных Шарпов из `OTCHET_<do_kruga>.md`; число попыток отчёта должно совпасть с числом по спискам карточек."""
    t = (Path(kat) / f"OTCHET_{do_kruga}.md").read_text(encoding="utf-8")
    m = re.search(r"N = попыток (\d+); N = открытий \d+; V дневных Шарпов = ([0-9.e+-]+)", t)
    if not m:
        raise ValueError(f"OTCHET_{do_kruga}.md: нет строки «N = попыток …; V дневных Шарпов = …»")
    if int(m[1]) != popytok:
        raise ValueError(f"OTCHET_{do_kruga}.md: попыток {m[1]}, по спискам карточек {popytok}: V не от тех попыток")
    return float(m[2])
