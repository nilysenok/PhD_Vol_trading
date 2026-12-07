"""K32b (К-034): сводка точной устойчивости на 2022–03.02.2026 для пакета — из готовых `PAKET_I06_ustoj_2226_{bez_bumagi,sdvig,butstrap}.csv` (лист K33).
Без каждой бумаги — наименьший и наибольший Шарп и какие бумаги; сдвиги — сколько сохраняют знак и сколько выше 0,34; бутстрап — интервал 95 % и доля > 0.
Полный файл — `PAKET_I06_ustoj_2226.md`. Ничего не считается заново."""
import math

import pandas as pd

from .paket_tablicy import SLED, ZAKR, ch, v_kod

POROG_SDVIGA = 0.34             # наименьший из четырёх Шарпов базы (0,3446) округлён: «выше 0,34» — не хуже базы
ISP = ((ZAKR, "зак."), (SLED, "след."))


def _imya(vid, chast):
    return f"PAKET_{vid}_ustoj_2226_{chast}"


def bez_bumagi(D):
    """Таблица и строки: по (исполнение, стратегия) наименьший и наибольший Шарп «без бумаги» среди 17 (с дивидендами) и бумаги; csv-строки."""
    t = D.csv(_imya(D.vid, "bez_bumagi"))
    t = t[(t["opredelenie"] == "s_dividendami")]
    st, rows = [f"{'без бумаги':<12}{'база':>6}{'min':>6}{'бумага':>8}{'max':>6}{'бумага':>8}"], []
    for isp, nazv in ISP:
        for s in ("S1", "S2"):
            x = t[(t["ispolnenie"] == isp) & (t["strategiya"] == s)]
            baza = float(x[x["tip"] == "все"]["sharpe_izbytochnyj"].iloc[0])
            b = x[x["tip"] == "бумага"].sort_values(["sharpe_izbytochnyj", "bez_bumagi"])
            lo, hi = b.iloc[0], b.iloc[-1]
            st.append(f"{nazv + ' ' + s:<12}{ch(baza, 2, 6)}{ch(lo['sharpe_izbytochnyj'], 2, 6)}{lo['bez_bumagi']:>8}"
                      f"{ch(hi['sharpe_izbytochnyj'], 2, 6)}{hi['bez_bumagi']:>8}")
            rows.append({"chast": "bez_bumagi", "ispolnenie": isp, "strategiya": s, "baza": baza, "min": lo["sharpe_izbytochnyj"], "min_bumaga": lo["bez_bumagi"],
                         "max": hi["sharpe_izbytochnyj"], "max_bumaga": hi["bez_bumagi"], "bumag": len(b)})
    return st, rows


def porog_sdviga(D, baza):
    """Порог «выше базы»: у I06 — 0,34 (наименьший из четырёх Шарпов базы 0,3446 округлён вниз); у других вариантов — та же база, округлённая вниз до сотых (K40)."""
    return POROG_SDVIGA if D.vid == "I06" else math.floor(baza * 100) / 100


def sdvigi(D):
    """По каждому сдвигу — наименьший из четырёх Шарпов (`min4`, оба исполнения, S1 и S2): сохраняет знак (> 0), выше порога (I06 — 0,34). (строки, csv-строки, n, знак, выше)."""
    t = D.csv(_imya(D.vid, "sdvig"))
    k = t[t["bazovoe"] == 0].groupby("sdvig", sort=False)["min4"].min()
    baza = float(t[t["bazovoe"] == 1]["min4"].min())
    por = porog_sdviga(D, baza)
    rows = [{"chast": "sdvig", "sdvig": a, "min4": float(m), "znak_sohranen": int(m > 0), "vyshe_0_34": int(m > por), "baza_min4": baza} for a, m in k.items()]
    return len(k), int((k > 0).sum()), int((k > por).sum()), baza, rows


def sdvigi_sled(D):
    """K40c (Д2): внутридневной вариант — Шарп и сделки S1 и S2 по каждому сдвигу на следующем баре (из `PAKET_<id>_ustoj_2226_sdvig.csv`); счёт без слова «выполнено»:
    по сдвигам, меняющим S1, — сколько сохраняют знак и (б) (Шарп > 0,5, сделок ≥ 50); сдвиги порога S2 S1 не меняют (проверяется: S1 равен базе). (строки, фраза, csv-строки)."""
    t = D.csv(_imya(D.vid, "sdvig"))
    t = t[t["ispolnenie"] == SLED].set_index("sdvig")
    baza = t.loc["baza"]
    st, rows, menyaet = [f"{'сдвиг':<14}{'S1':>7}{'сд.S1':>7}{'S2':>7}{'сд.S2':>7}"], [], {}
    for imya, r in t.iterrows():
        s2 = imya != "baza" and "porog@S2" in str(r["parametr"])
        if s2 and not (abs(r["sharpe_izbytochnyj_S1"] - baza["sharpe_izbytochnyj_S1"]) < 1e-9 and r["sdelok_S1"] == baza["sdelok_S1"]):
            raise ValueError(f"{imya}: сдвиг порога S2 изменил S1 — расчёт нельзя считать независимым")
        menyaet[imya] = not s2
        st.append(f"{imya + ('*' if imya == 'baza' else ''):<14}{ch(r['sharpe_izbytochnyj_S1'], 2, 7)}{int(r['sdelok_S1']):>7}{ch(r['sharpe_izbytochnyj_S2'], 2, 7)}{int(r['sdelok_S2']):>7}")
        rows.append({"chast": "sdvig_sled", "ispolnenie": SLED, "sdvig": imya, "sharpe_S1": r["sharpe_izbytochnyj_S1"], "sdelok_S1": r["sdelok_S1"],
                     "sharpe_S2": r["sharpe_izbytochnyj_S2"], "sdelok_S2": r["sdelok_S2"], "menyaet_S1": int(menyaet[imya])})
    z = t.drop(index="baza")
    dv =lambda x: (int((x["sharpe_izbytochnyj_S1"] > 0).sum()), int(((x["sharpe_izbytochnyj_S1"] > 0.5) & (x["sdelok_S1"] >= 50)).sum()))
    z1, z2 = z[[menyaet[i] for i in z.index]], z[[not menyaet[i] for i in z.index]]
    a = dv(z1)
    c = (int((z["sharpe_izbytochnyj_S2"] > 0).sum()), int(((z["sharpe_izbytochnyj_S2"] > 0.5) & (z["sdelok_S2"] >= 50)).sum()))
    fraza = (f"Следующий бар, `*` — база. По сдвигам, меняющим S1 ({len(z1)}): знак Шарпа S1 сохраняют {a[0]} из {len(z1)}, условие (б) (Шарп > 0,5, сделок ≥ 50) — {a[1]} из {len(z1)}. "
             f"Сдвиги порога S2 ({len(z2)}) S1 не меняют. S2 (справочно), все {len(z)} сдвигов: знак сохраняют {c[0]} из {len(z)}, (б) — {c[1]} из {len(z)}.")
    return st, fraza, rows


def sdvigi_sled_s2(D):
    """K43: предмет пакета — S2: все сдвиги меняют только S2 (проверяется: S1 равен базе при каждом сдвиге); Шарп и сделки S1 и S2 на следующем баре, итог по S2: знак и (б)
    (Шарп > 0,5, сделок ≥ 50) — «k из n». Условие (е) на открытом периоде не считается (файл сдвигов её не содержит). (строки, фраза, csv-строки)."""
    t = D.csv(_imya(D.vid, "sdvig"))
    t = t[t["ispolnenie"] == SLED].set_index("sdvig")
    baza = t.loc["baza"]
    st, rows = [f"{'сдвиг':<14}{'S1':>7}{'сд.S1':>7}{'S2':>7}{'сд.S2':>7}"], []
    for imya, r in t.iterrows():
        if imya != "baza" and not (abs(r["sharpe_izbytochnyj_S1"] - baza["sharpe_izbytochnyj_S1"]) < 1e-9 and r["sdelok_S1"] == baza["sdelok_S1"]):
            raise ValueError(f"{imya}: сдвиг S2 изменил S1 — расчёт нельзя считать независимым")
        st.append(f"{imya + ('*' if imya == 'baza' else ''):<14}{ch(r['sharpe_izbytochnyj_S1'], 2, 7)}{int(r['sdelok_S1']):>7}{ch(r['sharpe_izbytochnyj_S2'], 2, 7)}{int(r['sdelok_S2']):>7}")
        rows.append({"chast": "sdvig_sled", "ispolnenie": SLED, "sdvig": imya, "sharpe_S1": r["sharpe_izbytochnyj_S1"], "sdelok_S1": r["sdelok_S1"],
                     "sharpe_S2": r["sharpe_izbytochnyj_S2"], "sdelok_S2": r["sdelok_S2"], "menyaet_S1": 0})
    z = t.drop(index="baza")
    n, a = len(z), (int((z["sharpe_izbytochnyj_S2"] > 0).sum()), int(((z["sharpe_izbytochnyj_S2"] > 0.5) & (z["sdelok_S2"] >= 50)).sum()))
    fraza = (f"Следующий бар, `*` — база. Предмет — S2; все {n} сдвигов меняют только S2 (S1 равна базе). Знак Шарпа S2 сохраняют {a[0]} из {n}, "
             f"условие (б) (Шарп > 0,5, сделок ≥ 50) — {a[1]} из {n}.")
    return st, fraza, rows


def butstrap(D):
    """Интервал 95 % и доля повторов с Шарпом > 0: S1, S2 при обоих исполнениях (строки «оба» — в csv `…_ustoj_2226_butstrap.csv`)."""
    t = D.csv(_imya(D.vid, "butstrap"))
    t = t[t["strategiya"].isin(["S1", "S2"]) & t["sharpe"].notna()]
    st, rows = [f"{'':<9}{'Шарп':>6}{'2,5%':>7}{'97,5%':>7}{'>0':>8}"], []
    for r in t.itertuples():
        nazv = ("зак. " if r.ispolnenie == ZAKR else "след. ") + r.strategiya
        st.append(f"{nazv:<9}{ch(r.sharpe, 2, 6)}{ch(r.p2_5, 2, 7)}{ch(r.p97_5, 2, 7)}{r.dolya_gt0 * 100:7.1f}%")
        rows.append({"chast": "butstrap", "ispolnenie": r.ispolnenie, "strategiya": r.strategiya, "sharpe": r.sharpe, "p2_5": r.p2_5, "p97_5": r.p97_5,
                     "dolya_gt0": r.dolya_gt0, "povtorov": r.povtorov})
    return st, rows


def svodka(D):
    """(строки markdown, csv `PAKET_I06_6_ustoj_2226`): три сводки со ссылкой на полный файл."""
    if not all((D.kat / f"{_imya(D.vid, k)}.csv").exists() for k in ("bez_bumagi", "sdvig", "butstrap")):
        return ([f"Точный счёт на 2022–03.02.2026 не выполнен: нет `{_imya(D.vid, 'bez_bumagi')}.csv` / `_sdvig.csv` / `_butstrap.csv`. Его делает сценарий устойчивости ворот (лист K33; чтения — в "
                 "`PROSMOTRY.csv`); после запуска пакет пересобирается и раздел заполняется.", ""],
                pd.DataFrame([{"chast": "ne_poschitano", "ispolnenie": "", "strategiya": ""}]))
    st1, r1 = bez_bumagi(D)
    if D.isp == SLED:                                                        # K40c (Д2): внутридневной вариант — S1 и S2 отдельно на следующем баре
        st2, fraza2, r2 = sdvigi_sled_s2(D) if D.predmet == "S2" else sdvigi_sled(D)
        sdvig_md = [*v_kod(st2), "", fraza2, ""]
    else:
        n, znak, vyshe, baza, r2 = sdvigi(D)
        sdvig_md = [f"Сдвиги на один шаг: {n}. Знак сохраняют (наименьший из четырёх Шарпов > 0) {znak} из {n}; выше {porog_sdviga(D, baza):.2f} (база: {baza:.4f}) — {vyshe} из {n}. "
                    "Сдвиг считается по наименьшему из четырёх Шарпов: S1 и S2 при закрытии t и следующем баре.", ""]
    st3, r3 = butstrap(D)
    md = ["Точный счёт на 2022–03.02.2026 сделан (лист K33, основной ряд ставки): без каждой бумаги, сдвиг параметров, блочный бутстрап. Чтения записаны в "
          "`PROSMOTRY.csv` как просмотры и включены в N поправки (раздел 7). Здесь — сводка; полный счёт (все бумаги, все сдвиги, оба определения) — "
          f"`{_imya(D.vid, 'bez_bumagi').replace('_bez_bumagi', '')}.md` и три csv рядом. Определение: с дивидендами; Шарп избыточный годовой, календарная шкала.", "",
          "Без каждой бумаги (портфель из 16): база — Шарп из всех 17; min, max — наименьший и наибольший среди 17 вариантов «без бумаги»:", *v_kod(st1), "",
          *sdvig_md,
          "Блочный бутстрап дневного ряда портфеля (интервал 95 %; > 0 — доля повторов с Шарпом выше нуля):", *v_kod(st3), ""]
    return md, pd.DataFrame(r1 + r2 + r3)
