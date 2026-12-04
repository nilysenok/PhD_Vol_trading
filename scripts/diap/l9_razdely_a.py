"""L9: таблицы 1 и 2 (напечатано и воспроизведено), определения «сделок в год» и «доли прибыльных», сверка со скриптом
рисунка. Все числа — из таблиц."""
from l9_format import NET, Otkaz, fmt, fmt_kak_est, md_table, ochistit, stroka

NAZV = {  # показатель в l6_svod → (название, знаков в «воспроизведено», в процентах)
    "sharpe_skhema_pechati": ("Шарп (по схеме печати)", 3, False),
    "dohodnost_pct": ("Доходность, % годовых", 2, True),
    "ekspoziciya_pct": ("Экспозиция", 2, True),
    "sdelok_v_god": ("Сделок в год", 2, False),
    "prosadka_pct": ("Просадка", 2, True),
    "dolya_pribylnyh_dnej_pct": ("Доля прибыльных (дней в позиции)", 2, True),
    "korrelyaciya": ("Корреляция доходностей S5 и S6 (торговые, равные веса)", 3, False),
}
KRATKO = {"sharpe_skhema_pechati": "Шарп", "dohodnost_pct": "доходность", "ekspoziciya_pct": "экспозиция",
          "sdelok_v_god": "сделок в год", "prosadka_pct": "просадка", "dolya_pribylnyh_dnej_pct": "доля прибыльных",
          "korrelyaciya": "корреляция S5 и S6"}
OSNOVA = {"vhody_iz_nulya": "входы из нулевой позиции", "otrezki_odnogo_znaka":
          "отрезки позиции одного знака (разворот — два)", "dni_s_poziciej": "дни в позиции с положительной доходностью",
          "sdelki": "сделки с положительным результатом после комиссии"}
DELITEL = {"4_kalendarnyh_goda": "на 4 календарных года", "n_dnej/252": "на число дней, делённое на 252", "": ""}
USRED = {"srednee_po_17": "среднее по всем бумагам", "srednee_po_bumagam_s_poziciyami": "среднее по бумагам с позициями",
         "portfel_celikom": "сумма по портфелю целиком", "vse_vmeste": "все дни (сделки) всех бумаг вместе"}
POKAZ_OPR = {"sdelok_v_god": "Сделок в год", "dolya_pribylnyh": "Доля прибыльных, %"}
MASSIV = {"ret": ("Доходность, % годовых", True), "exp": ("Экспозиция", True), "wr": ("Доля прибыльных", True),
          "mdd": ("Просадка", True), "tpy": ("Сделок в год", False)}
DA = {"да": "да", "нет": "нет"}


def imya_pokazatelya(r):
    """«сделок в год у S5», «корреляция S5 и S6» — для текста."""
    k = KRATKO[r["pokazatel"]]
    return k if r["strategiya"] == "S5-S6" else f"{k} у {r['strategiya']}"


def dopusk(r, pct):
    return f"от {fmt_kak_est(r['dopusk_min'], pct)} до {fmt_kak_est(r['dopusk_max'], pct)}"


def pojasneniya_tablicy1(n):
    return ["",
            "Как читать. Отклонение = (воспроизведено − напечатано) / |напечатано|; для отрицательной просадки так же "
            "(плюс — просадка меньше напечатанной по модулю). Допуск — напечатанное число ±5 %.",
            f"«Схема печати» — как собран портфель в диссертации: S5 — веса, обратные волатильности бумаги на прошлых "
            f"годах; S6 — равные веса. Доходность, экспозиция, сделки, просадка и доля прибыльных — средние по {n} бумагам "
            "(каждая бумага считается отдельно); Шарп и корреляция — по портфелю."]


def tablica1(dannye, period, nomer, podpis, n=None, vstuplenie=()):
    """Таблица 1/2: шесть показателей S5, шесть S6 и корреляция — напечатано и воспроизведено."""
    rows = [r for r in dannye["l6_svod"] if r["period"] == period]
    if len(rows) != 13:
        raise Otkaz(f"в l6_svod для периода {period} строк {len(rows)}, нужно 13")
    out, vne, stroki = [f"### Таблица {nomer}. {podpis}", ""], [], []
    for r in rows:
        imya, nd, pct = NAZV[r["pokazatel"]]
        pref = "" if r["strategiya"] == "S5-S6" else f"{r['strategiya']}: "
        stroki.append([pref + imya, fmt_kak_est(r["napechatano"], pct), fmt(r["vosproizvedeno"], nd, pct),
                       fmt(r["otklonenie_pct"], 2, True, True), dopusk(r, pct), r["v_predelah_5pct"]])
        if r["v_predelah_5pct"] != "да" or r["prichina"]:
            vne.append((pref + imya, r))
    out += md_table(["Показатель", "Напечатано", "Воспроизведено", "Отклонение, %", "Допуск ±5 % (от — до)",
                     "В пределах"], stroki)
    v = sum(r["v_predelah_5pct"] == "да" for r in rows)
    out += ["", f"В пределах ±5 %: {v} из {len(rows)}."]
    out += list(vstuplenie)
    for imya, r in vne:
        gde = "Вне ±5 %" if r["v_predelah_5pct"] != "да" else "В пределах ±5 %, но с пометкой"
        out.append(f"- {gde}: {imya}. Причина из таблицы: {ochistit(r['prichina']) or NET}. "
                   f"При округлении до напечатанных знаков совпадает: {r['sovpadaet_pri_okruglenii']}.")
    if n:
        out += pojasneniya_tablicy1(n)
    return out + [""]


def kak_schitaetsya(r):
    slova = f"{OSNOVA[r['osnova']]}; {USRED[r['usrednenie']]}"
    return slova + (f"; {DELITEL[r['delitel']]}" if DELITEL[r["delitel"]] else "")


def stroka_opredeleniya(r):
    nap = f"{fmt_kak_est(r['napechatano_S5'])} / {fmt_kak_est(r['napechatano_S6'])}"
    daet = f"{DA[r['daet_napechatannoe_S5']]} / {DA[r['daet_napechatannoe_S6']]}"
    return [POKAZ_OPR[r["pokazatel"]], kak_schitaetsya(r), fmt(r["S5"], 2), fmt(r["S6"], 2), nap, daet,
            DA[r["stoit_v_per_ticker_stats"]]]


ZAG_OPR = ["Показатель", "Как считается", "S5", "S6", "Напечатано (S5 / S6)", "Даёт напечатанное при округлении (S5 / S6)",
           "Так считал генератор печати"]


def opredeleniya_polnye(dannye):
    """Приложение: все определения «сделок в год» и «доли прибыльных» (период 1)."""
    return ["### Таблица П1. Все определения сделок в год и доли прибыльных (период 1)", "",
            *md_table(ZAG_OPR, [stroka_opredeleniya(r) for r in dannye["l6_opredeleniya"]]), ""]


def sverka_risunka(dannye):
    """Приложение: сверка со скриптом рисунка (числа в скрипте вписаны вручную)."""
    out = ["### Таблица П2. Сверка со скриптом рисунка", "",
           "Числа в скрипте рисунка вписаны вручную; сравнение со средним по бумагам из файла напечатанных показателей "
           "по бумагам:", ""]
    fs = []
    for r in dannye["l6_fig41_sverka"]:
        imya, pct = MASSIV[r["massiv"]]
        fs.append([r["strategiya"], imya, fmt_kak_est(r["v_fig"], pct), fmt(r["srednee_csv"], 2, pct),
                   fmt(r["okrugleno_do_1"], 1, pct), DA[r["sovpadaet"]], fmt(r["srednee_nashe_neokrugl"], 2, pct)])
    out += md_table(["Стратегия", "Показатель", "В скрипте рисунка", "Среднее по файлу по бумагам",
                     "Округлено до одного знака", "Совпадает", "Наше среднее без округления"], fs)
    return out + [""]


def nashe(dannye, **kl):
    return stroka(dannye["l6_opredeleniya"], **kl)
