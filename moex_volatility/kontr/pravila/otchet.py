"""K19: сценарий отчёта круга. `python3 -m moex_volatility.kontr.pravila.otchet --krug N --out docs/plany/kontr/pravila [--vhod <каталог csv>]`.

Пишет `OTCHET_N.md` и `SVOD_OTKRYTIJ.csv`. Читает ТОЛЬКО csv результатов из каталога `--vhod` (по умолчанию `--out`): `KRUG_*.csv`, `KRUG_*_bezdiv.csv`,
`KRUG_*_poloviny.csv`, `KRUG_*_momenty.csv`, `VOROTA_REESTR.csv`, `VOROTA_<id>*.csv`, `USTOJCHIVOST_<id>_sdvig.csv`. Данных ворот (`out/pravila/vorota/`)
не читает: путь с этим каталогом — отказ. Правила — `PRAVILA_2.md`, дополнение 06.12.2026 15:40, пп. 4–5.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dsr, otchet_semejstva as sem, otchet_tablica as T

ZAKRYTIE, SLED = "zakrytie_t", "otkrytie_t1"
OSNOVNOJ, DO_2025, JAN_FEV_2026 = "osnovnoj", "2022_2025", "2026_01_02"         # срезы ворот (`srezy.py`)
VOROTA_DNEJ = len(pd.bdate_range("2022-01-03", "2026-02-03"))       # T для нормального приближения (C08): рабочие дни ворот
RAZR_DNEJ = len(pd.bdate_range("2015-03-27", "2021-12-30"))
OGOVORKA = ("период 2022–03.02.2026 — выборка отбора; лучший из K открытых завышен отбором; "
            "отложенная выборка не открывалась")
K14 = "258 попыток К-014 на 2022–2025 (без дивидендов; в счётчик выше не входят)"
KOLONKI_SVODA = ["variant", "vremya", "krug_razrabotki", "opredelenie_razrabotki", "opredelenie_vorot", "S1_sharpe_razr", "S2_sharpe_razr",
                 "S1_sharpe_vorota", "S2_sharpe_vorota", "mera_razr", "planka_razr", "mera_vorota", "planka_vorota", "znak_S1_sovpal",
                 "znak_S2_sovpal", "znak_oba_sovpali", "primechanie", "shkala_razr", "shkala_vorota", "S1_sharpe_2022_2025", "S2_sharpe_2022_2025",
                 "mera_2022_2025", "planka_2022_2025"]


class Vhod:
    """Чтение csv из каталога; любой путь внутри `out/pravila/vorota` — отказ (данные ворот отчёт не читает)."""

    def __init__(self, katalog):
        self.kat = Path(katalog)

    def csv(self, imya):
        p = self.kat / f"{imya}.csv"
        if re.search(r"out[/\\]pravila[/\\]vorota", str(p.resolve())):
            raise PermissionError(f"отчёт не читает данные ворот: {p}")
        return pd.read_csv(p) if p.exists() else None

    def nomera_krugov(self):
        return sorted(int(m.group(1)) for p in self.kat.glob("KRUG_*.csv") if (m := re.fullmatch(r"KRUG_(\d+)\.csv", p.name)))


def stroka(df, vid, isp):
    if df is None:
        return None
    x = df[(df["variant"] == vid) & (df["ispolnenie"] == isp)]
    return x.iloc[0] if len(x) else None


class Dannye:
    """Все таблицы отчёта: круги, реестр, ворота открытых вариантов."""

    def __init__(self, kat):
        self.v = Vhod(kat)
        self.nomera = self.v.nomera_krugov()
        self.krugi = {n: self.v.csv(f"KRUG_{n}") for n in self.nomera}
        r = self.v.csv("VOROTA_REESTR")
        self.reestr = r if r is not None else pd.DataFrame(columns=["variant", "vremya"])
        self.otkryty = list(self.reestr["variant"])

    def razrabotka(self, vid, isp=ZAKRYTIE, suf=""):
        """(номер круга, строка) варианта в самом позднем круге, где он есть; suf = '_bezdiv' — справочное определение того же круга."""
        for n in reversed(self.nomera):
            if stroka(self.krugi[n], vid, isp) is not None:
                return n, stroka(self.v.csv(f"KRUG_{n}{suf}") if suf else self.krugi[n], vid, isp)
        return None, None

    def vorota(self, vid, isp=ZAKRYTIE, suf="", srez=OSNOVNOJ):
        """Строка ворот открытого варианта для среза `srez` (K20); файл до К-022 (C08) без столбца `srez` — только основной период (остальные — None)."""
        df = self.v.csv(f"VOROTA_{vid}{suf}")
        if df is not None and "srez" in df.columns:
            df = df[df["srez"] == srez]
        elif srez != OSNOVNOJ:
            return None
        return stroka(df, vid, isp)

    def shkala_vorot(self, vid):
        """«kalendarnaya» (файл со срезами, K20) или «252» (открыто до К-022)."""
        df = self.v.csv(f"VOROTA_{vid}")
        return "kalendarnaya" if df is not None and "srez" in df.columns else "252"

    def shkala_kruga(self, n):
        """«kalendarnaya», если у круга есть `_momenty` со столбцом `let` (ключ карточки `shkala`, K20); иначе «252»."""
        df = self.v.csv(f"KRUG_{n}_momenty")
        return "kalendarnaya" if df is not None and "let" in df.columns else "252"

    def momenty(self, vid, strategiya, vorota, krug=None, srez=OSNOVNOJ):
        """Строка `_momenty` основного определения, исполнение «закрытие t»; None — файла или строки нет (до K19; для среза — до К-022)."""
        df = self.v.csv(f"VOROTA_{vid}_momenty") if vorota else self.v.csv(f"KRUG_{krug}_momenty") if krug else None
        if df is None:
            return None
        if vorota and "srez" in df.columns:
            df = df[df["srez"] == srez]
        elif vorota and srez != OSNOVNOJ:
            return None
        x = df[(df["variant"] == vid) & (df["ispolnenie"] == ZAKRYTIE) & (df["strategiya"] == strategiya) & (df["opredelenie"] == "s_dividendami")]
        return x.iloc[0] if len(x) else None

    def sdvigi(self, vid):
        """(k, n): сколько сдвигов параметра сохраняют (б) из скольких; None — файла нет."""
        df = self.v.csv(f"USTOJCHIVOST_{vid}_div_sdvig")                 # K21 (V15): с дивидендами, если есть; старый файл — без дивидендов
        if df is None:
            df = self.v.csv(f"USTOJCHIVOST_{vid}_sdvig")
        if df is None:
            return None, None
        sd = df[df["bazovoe"] == 0].groupby(["parametr", "znachenie"])["b_vypolneno"].min()
        return int(sd.sum()), int(len(sd))


def proshel_razrabotku(df, vid):
    """(а) не «мало сделок» и (б) Шарп S1 и S2 > 0,5 при обоих исполнениях (основное определение)."""
    x = df[df["variant"] == vid]
    return len(x) == 2 and (x["malo_sdelok"] == 0).all() and (x[["S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj"]] > 0.5).all().all()


def sharpy_popytok(d):
    """Дневные Шарпы S1 и S2 каждой попытки на разработке (основное определение; строки всех `KRUG_*.csv`) для V.
    Круги шкалы 252 — годовой / √252; круги в календарной шкале (K20) — `sharpe_dnevnoj` из `_momenty` (mean/std, шкалы не содержит)."""
    out = []
    for n in d.nomera:
        if d.shkala_kruga(n) == "kalendarnaya":
            m = d.v.csv(f"KRUG_{n}_momenty")
            out.append(m[m["opredelenie"] == "s_dividendami"]["sharpe_dnevnoj"].values)
        else:
            x = d.krugi[n]
            out.append(np.r_[x["S1_sharpe_izbytochnyj"].values, x["S2_sharpe_izbytochnyj"].values] / math.sqrt(dsr.GODOVAYA_SHKALA))
    return np.concatenate(out)


def chislo_popytok(d):
    return sum(len(d.krugi[n]) for n in d.nomera)


def moment_ili_norma(m, sharpe_god, t_norma):
    """(SR дневной, T, асимметрия, эксцесс, «норма») — из `_momenty`, а без неё нормальное приближение (асимметрия 0, эксцесс 3)."""
    if m is not None:
        return float(m["sharpe_dnevnoj"]), int(m["dnej"]), float(m["asimmetriya"]), float(m["ekscess"]), False
    return dsr.dnevnoj(float(sharpe_god)), t_norma, 0.0, 3.0, True


def luchshij(d, vorota):
    """Открытый вариант с наибольшим наименьшим из Шарпов S1, S2 (основное исполнение): на воротах или на разработке. (id, строка) либо (None, None)."""
    luch, lm = None, -math.inf
    for vid in d.otkryty:
        st = d.vorota(vid) if vorota else d.razrabotka(vid)[1]
        if st is None:
            continue
        m = min(st["S1_sharpe_izbytochnyj"], st["S2_sharpe_izbytochnyj"])
        if m > lm:
            luch, lm = (vid, st), m
    return luch or (None, None)


def dsr_luchshego(d, vorota, popytki, otkrytiya, V, srez=OSNOVNOJ):
    """Строки таблицы DSR для S1, S2: [(S, SR дн., T, γ₃, γ₄, DSR при N = попыток, DSR при N = открытий, «норма»)]; None — нет открытых.
    Лучший выбирается всегда по основному периоду (`luchshij`); `srez` = 2022_2025 — те же формулы для него на 2022–2025 (рядом; нет среза — пустой список)."""
    vid, st = luchshij(d, vorota)
    if vid is None:
        return None, []
    if vorota and srez != OSNOVNOJ:
        st = d.vorota(vid, srez=srez)
        if st is None:
            return vid, []
    krug = None if vorota else d.razrabotka(vid)[0]
    out = []
    for s in ("S1", "S2"):
        sr, t, g3, g4, norma = moment_ili_norma(d.momenty(vid, s, vorota, krug, srez), st[f"{s}_sharpe_izbytochnyj"], VOROTA_DNEJ if vorota else RAZR_DNEJ)
        out.append((s, sr, t, g3, g4, dsr.dsr(sr, t, g3, g4, V, popytki), dsr.dsr(sr, t, g3, g4, V, otkrytiya), norma))
    return vid, out


def znaki(d):
    """Совпадение знака Шарпа на разработке и на воротах по открытым вариантам: строки свода и счётчики (S1, S2, оба)."""
    stroki = []
    for i, r in d.reestr.iterrows():
        vid = r["variant"]
        krug, razr = d.razrabotka(vid)
        vor = d.vorota(vid)
        if razr is None or vor is None:
            stroki.append((r, krug, razr, vor, None))
            continue
        s = [bool(np.sign(razr[f"{x}_sharpe_izbytochnyj"]) == np.sign(vor[f"{x}_sharpe_izbytochnyj"])) for x in ("S1", "S2")]
        stroki.append((r, krug, razr, vor, s))
    return stroki


def svod(d, zn):
    """Строки `SVOD_OTKRYTIJ.csv`: по открытию — Шарпы, мера, планка на разработке и воротах (основное исполнение и определение), совпадение знака."""
    out = []
    for r, krug, razr, vor, s in zn:
        vid = r["variant"]
        bez_vor = d.v.csv(f"VOROTA_{vid}_bezdiv") is None            # у открытия без двойника ворота считались без дивидендов (C08)
        bez_razr = krug is not None and d.v.csv(f"KRUG_{krug}_bezdiv") is None
        pr = []
        if bez_vor:
            pr.append("ворота без дивидендов (открыто до K19)")
        if bez_razr:
            pr.append("разработка без дивидендов")
        if razr is None or vor is None:
            pr.append("нет строки разработки или ворот")
        g = lambda st, k: float("nan") if st is None else st[k]
        p25 = d.vorota(vid, srez=DO_2025)
        if p25 is None:
            pr.append("2022–2025: нет среза (открыт до К-022)")
        if krug is not None and d.shkala_kruga(krug) == "252":
            pr.append("шкала 252 (разработка)")
        if d.shkala_vorot(vid) == "252":
            pr.append("шкала 252 (ворота)")
        out.append({"variant": vid, "vremya": r["vremya"], "krug_razrabotki": krug, "opredelenie_razrabotki": "bez_dividendov" if bez_razr else "s_dividendami",
                    "opredelenie_vorot": "bez_dividendov" if bez_vor else "s_dividendami",
                    "S1_sharpe_razr": g(razr, "S1_sharpe_izbytochnyj"), "S2_sharpe_razr": g(razr, "S2_sharpe_izbytochnyj"),
                    "S1_sharpe_vorota": g(vor, "S1_sharpe_izbytochnyj"), "S2_sharpe_vorota": g(vor, "S2_sharpe_izbytochnyj"),
                    "mera_razr": g(razr, "mera"), "planka_razr": g(razr, "planka"), "mera_vorota": g(vor, "mera"), "planka_vorota": g(vor, "planka"),
                    "znak_S1_sovpal": "" if s is None else int(s[0]), "znak_S2_sovpal": "" if s is None else int(s[1]),
                    "znak_oba_sovpali": "" if s is None else int(all(s)), "primechanie": "; ".join(pr),
                    "shkala_razr": "" if krug is None else d.shkala_kruga(krug), "shkala_vorota": d.shkala_vorot(vid),
                    "S1_sharpe_2022_2025": g(p25, "S1_sharpe_izbytochnyj"), "S2_sharpe_2022_2025": g(p25, "S2_sharpe_izbytochnyj"),
                    "mera_2022_2025": g(p25, "mera"), "planka_2022_2025": g(p25, "planka")})
    return out


def chasti_chisel(d, zn):
    """Текст трёх чисел отчёта."""
    popytki, otkr = chislo_popytok(d), len(d.reestr)
    V = dsr.dispersiya_sharpov(sharpy_popytok(d))
    s = ["1. Попытки на разработке и открытия нарастающим итогом", "```", "круг  попыток  нарастающим"]
    itog = 0
    for n in d.nomera:
        itog += len(d.krugi[n])
        s.append(f"{n:>4}{len(d.krugi[n]):>9}{itog:>13}")
    s += [f"открытий: {otkr} (нарастающим итогом)"] + [f"  №{i + 1} {r['variant']} {str(r['vremya'])[:19]}" for i, r in d.reestr.iterrows()]
    s += ["```", K14, "", "2. DSR (Бейли — Лопес де Прадо; дневные единицы)",
          f"N = попыток {popytki}; N = открытий {otkr}; V дневных Шарпов = {V:.3e}"]
    for nazv, vorota, srez in (("лучшего открытого на 2022–2026", True, OSNOVNOJ), ("того же лучшего на 2022–2025 (рядом)", True, DO_2025),
                               ("лучшего открытого на разработке", False, OSNOVNOJ)):
        vid, rows = dsr_luchshego(d, vorota, popytki, otkr, V, srez)
        s.append(f"DSR {nazv}: " + ("открытых вариантов нет" if vid is None else f"{vid}" + ("" if rows else ": нет среза (открыт до К-022)")))
        if rows:
            s += ["```", "      SR дн.    T   γ3   γ4  N=поп.  N=отк."]
            s += [f"{r[0]:<3}{r[1]:>8.4f}{r[2]:>5}{r[3]:>5.1f}{r[4]:>5.1f}{r[5]:>8.3f}{r[6]:>8.3f}" + ("*" if r[7] else "") for r in rows]
            s.append("```")
            if any(r[7] for r in rows):
                s.append("* нормальное приближение (асимметрия 0, эксцесс 3, T по датам): нет `_momenty` (открыто до K19)")
    ok = [x for x in zn if x[4] is not None]
    k = [sum(x[4][i] for x in ok) for i in (0, 1)] + [sum(all(x[4]) for x in ok)]
    s += ["", "3. Совпадение знака Шарпа: разработка и 2022–2026", f"S1: {k[0]} из {len(ok)}; S2: {k[1]} из {len(ok)}; оба: {k[2]} из {len(ok)}",
          "Кандидаты берутся с Шарпом > 0,5 на разработке, поэтому это доля открытых с положительным Шарпом на 2022–2026."]
    return s + sem.tablica(d, zn)


def otchet(d, n):
    """Текст `OTCHET_N.md`."""
    krug = d.krugi[n]
    vse = list(dict.fromkeys(krug["variant"]))
    s = [f"# Отчёт круга {n}", "", "Источник: csv результатов (`PRAVILA_2.md`, дополнения 06.12.2026 15:40 и 16:00). Определение — с дивидендами; рядом без.",
         "Периоды: основной 2022–03.02.2026 и 2022–2025 рядом; январь–февраль 2026 — отдельной строкой, «не для выбора» (меры и планки у неё нет).",
         "Шкала «в год» — по календарным годам (G = календарные дни / 365,25); строки с пометкой «шкала 252» — деление на 252 (история, не пересчитаны).",
         "Попытки круга: " + str(len(krug)) + "; прежние круги без дивидендов не пересчитывались.", "", "## Варианты", ""]
    otkr_kruga = [v for v in vse if v in d.otkryty]
    polnye = [v for v in vse if proshel_razrabotku(krug, v) or v in otkr_kruga]
    for vid in polnye:
        razr = stroka(krug, vid, ZAKRYTIE)
        vor = (d.vorota(vid), d.vorota(vid, srez=DO_2025))                        # K20: основной период и 2022–2025 рядом
        r2 = lambda isp, suf="": (d.vorota(vid, isp, suf), d.vorota(vid, isp, suf, DO_2025))
        bz = d.v.csv(f"KRUG_{n}_bezdiv")
        pol = d.v.csv(f"KRUG_{n}_poloviny")
        pol = None if pol is None else pol[(pol["variant"] == vid) & (pol["ispolnenie"] == ZAKRYTIE)]
        ryadom = (stroka(bz, vid, ZAKRYTIE), r2(ZAKRYTIE, "_bezdiv"), stroka(krug, vid, SLED), r2(SLED))
        zag = "открыт" if vid in otkr_kruga else "не открыт; разработка"
        shk = [x for x, sh in (("разр.", d.shkala_kruga(n)), ("ворота", d.shkala_vorot(vid) if vid in otkr_kruga else None)) if sh == "252"]
        zag += f"; шкала 252: {', '.join(shk)}" if shk else ""
        k, m = d.sdvigi(vid)
        s += T.blokom(T.blok_varianta(vid, zag, razr, vor, ryadom, T.blok_poloviny(pol), T.stroka_d(k, m), d.vorota(vid, srez=JAN_FEV_2026),
                                      vid in otkr_kruga and vor[1] is None)) + [""]
    ostalnye = [v for v in vse if v not in polnye]
    if ostalnye:
        s += ["Остальные варианты круга: Шарп S1/S2 при закрытии t и при следующем баре, мера, планка.", ""]
        s += T.blokom([T.ZAGOLOVOK_STROK] + [T.stroka_varianta(v, stroka(krug, v, ZAKRYTIE), stroka(krug, v, SLED),
                                                                bool(stroka(krug, v, ZAKRYTIE)["malo_sdelok"])) for v in ostalnye])
    s += ["", "## Три числа", ""] + chasti_chisel(d, znaki(d)) + ["", OGOVORKA, ""]
    return "\n".join(s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--krug", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vhod", default=None)
    a = ap.parse_args(argv)
    d = Dannye(a.vhod or a.out)
    if a.krug not in d.krugi:
        print(f"нет KRUG_{a.krug}.csv в {a.vhod or a.out}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"OTCHET_{a.krug}.md").write_text(otchet(d, a.krug) + "\n", encoding="utf-8")
    pd.DataFrame(svod(d, znaki(d)), columns=KOLONKI_SVODA).to_csv(out / "SVOD_OTKRYTIJ.csv", index=False, float_format="%.10g", lineterminator="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
