"""L9: раздел «Что править в тексте диссертации». Выводы берутся из флагов таблиц (`v_predelah_5pct`, `sovpadaet_pri_okruglenii`)."""
from l9_format import ZNAKOV, fmt, fmt_kak_est, komissiya, md_table, ochistit, stroka, znakov_v_pechati
from l9_glavnoe import god_s_vyhodnymi, konec, opr, svod
from l9_razdely_a import DA, ZAG_OPR, dopusk, kak_schitaetsya

SDELKI = [("vhody_iz_nulya", "4_kalendarnyh_goda", "srednee_po_17"),
          ("vhody_iz_nulya", "n_dnej/252", "srednee_po_bumagam_s_poziciyami")]
DOLYA = [("dni_s_poziciej", "", "srednee_po_bumagam_s_poziciyami"), ("sdelki", "", "srednee_po_17")]
GENERATOR = {"sdelok_v_god": ("vhody_iz_nulya", "n_dnej/252", "srednee_po_17"),
             "dolya_pribylnyh": ("dni_s_poziciej", "", "srednee_po_17")}


def stroka_tablicy(r):
    nap = f"{fmt_kak_est(r['napechatano_S5'])} / {fmt_kak_est(r['napechatano_S6'])}"
    daet = f"{DA[r['daet_napechatannoe_S5']]} / {DA[r['daet_napechatannoe_S6']]}"
    imya = "Сделок в год" if r["pokazatel"] == "sdelok_v_god" else "Доля прибыльных, %"
    return [imya, kak_schitaetsya(r), fmt(r["S5"], 2), fmt(r["S6"], 2), nap, daet, DA[r["stoit_v_per_ticker_stats"]]]


def tablica_opredelenij(dannye):
    """Определение генератора печати и два соседних — для сделок в год и доли прибыльных (все — в таблице П1)."""
    st = []
    for pok, nabor in (("sdelok_v_god", SDELKI), ("dolya_pribylnyh", DOLYA)):
        for osn, delit, usr in (GENERATOR[pok], *nabor):
            st.append(stroka_tablicy(opr(dannye, pok, osn, delit, usr)))
    return md_table(ZAG_OPR, st)


def _sdelki(dannye, strat):
    """Предложение про «сделок в год» стратегии: по флагам строки l6_svod, не шаблон."""
    r = svod(dannye, "P1", strat, "sdelok_v_god")
    vne = r["v_predelah_5pct"] != "да"
    sovp = r["sovpadaet_pri_okruglenii"] == "да"
    nap = fmt_kak_est(r["napechatano"])
    z = ZNAKOV[znakov_v_pechati(r["napechatano"])]
    t = f"Сделок в год, {strat}: "
    t += (f"печатать {fmt(r['vosproizvedeno'], 2)} вместо {nap}: " if vne else f"число {nap} менять не требуется: ")
    t += (f"расчётное {fmt(r['vosproizvedeno'], 3)} {'вне допуска' if vne else 'в пределах допуска'} ±5 % от напечатанного "
          f"({dopusk(r, False)}); при округлении до {z} {'совпадает' if sovp else 'не совпадает'}.")
    return t + (f" Решение владельца: {ochistit(r['resheno_vladelcem'])}." if r["resheno_vladelcem"] else "")


def pravki_teksta(dannye, n):
    """Раздел 3: что править в тексте диссертации."""
    svod5 = stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period="P1")
    bez = int(svod5["bumag_bez_pozicij"])
    dolya = opr(dannye, "dolya_pribylnyh", "dni_s_poziciej", "", "srednee_po_bumagam_s_poziciyami")
    sh5 = svod(dannye, "P1", "S5", "sharpe_skhema_pechati")
    god = god_s_vyhodnymi(dannye)
    out = ["## 3. Что править в тексте диссертации", "",
           f"- {_sdelki(dannye, 'S5')}", f"- {_sdelki(dannye, 'S6')}",
           f"- Доля прибыльных — это доля прибыльных дней в позиции (не сделок), среднее по {n} бумагам; у S5 {bez} бумаги "
           f"без позиций входят нулями; по {n - bez} бумагам с позициями — {fmt(dolya['S5'], 2, True)}.",
           f"- Период таблиц — по {konec(dannye, 'P1')}, а не по {konec(dannye, 'P2')}.",
           f"- Шарп S5 {fmt_kak_est(sh5['napechatano'])} напечатан по схеме весов, обратных волатильности, а не при равных весах "
           f"(при равных весах {fmt(stroka(dannye['l7_svod'], variant='V0', strategiya='S5', period='P1')['sharpe_ew'], 3)}).",
           f"- Указать, что параметры года выбирались на окне, включающем этот год, и при комиссии отбора "
           f"{komissiya('COMM_ISHODNAYA')} %.",
           f"- Указать, что в {god['god']} году в данных {god['dat_v_vyhodnye']} дат выходного дня, а «сделок в год» и годовые "
           "величины считаются по числу дат, делённому на 252.",
           "", "Определение, по которому считал генератор печати, и два соседних (все определения — в приложении, таблица П1):", ""]
    return out + tablica_opredelenij(dannye) + [""]
