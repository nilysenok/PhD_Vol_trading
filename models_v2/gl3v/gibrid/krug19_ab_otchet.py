"""Раздел отчёта с числами (`OTCHET_AB.md`, между метками `<!-- CHISLA:<ступень> -->` и `<!-- /CHISLA:<ступень> -->`) из записанных таблиц `*_AB.csv` ступени: состав набора, покрытие, лестница, шесть чисел, значимость, хрупкость, рекомендации с проигрышем,
p̂ во времени, принятие слоя, период по 03.02.2026. Текст вне меток руками, чисел прогона не содержит. Строки блоков ≤ 60 знаков (проверяет тест). Пересобирается при каждой записи ступени (`krug19_ab`).
"""
from __future__ import annotations

import re
import textwrap

import numpy as np
import pandas as pd

from .krug1 import GOR

IMENA = {"G7d": "Г7д", "G18d": "Г18д", "G18r": "Г18р", "G19d": "Г19д", "G19r": "Г19р", "G19r_p": "Г19р-п", "G19r_zh": "Г19р-ж", "S19d": "С19д", "S19r": "С19р"}
PERIODY = (("full", "full"), ("T2019", "т2019"), ("full_bez2022", "без 2022"))
ISHOD = {"utverzhdeno_inache": "утв.иначе", "otkloneno": "отклонена", "izmeneno": "изменена", "otozvano": "отозвана", "pereneseno": "перенесена", "утверждена": "утв.", "изменена": "изменена"}


def tab(out_t, nazv: str, stupen: str) -> pd.DataFrame:
    d = pd.read_csv(out_t / f"{nazv}.csv")
    return d[d["stupen"] == stupen].drop(columns="stupen").reset_index(drop=True)


def blok(lines: list) -> str:
    return "```\n" + "\n".join(lines) + "\n```"


def b_sostav(sost: pd.DataFrame, rek: pd.DataFrame) -> str:
    """Состав наборов: рекомендаций по исходам (расширенный набор) и сведение случаев."""
    r = rek[rek["v_rasshirennom"] == "да"]
    otk = lambda s: int(r["ishod"].isin(s).sum())
    sv = dict(zip(sost["pokazatel"], sost["znachenie"]))
    L = [f"Рекомендаций в наборе: {len(r)}", f"  утверждены без изменения: {int((r['v_a'] == 'да').sum())}", f"  утверждены иначе / изменены: {otk(['utverzhdeno_inache', 'izmeneno']) + int(((r['istochnik'] == 'vyplachennoe') & (r['v_a'] == 'нет')).sum())}",
         f"  отклонены: {otk(['otkloneno'])}; отозваны: {otk(['otozvano'])}", f"  перенесены: {otk(['pereneseno'])}", f"  из выплаченных событий: {int((r['istochnik'] == 'vyplachennoe').sum())}; из NEUTV: {int((r['istochnik'] == 'neutv').sum())}",
         f"Прежний набор (выплаченные): {sv['rek_v_prezhnem_nabore']}", f"Жёсткий набор: {sv['rek_v_zhestkom_nabore']} (плюс {len(rek) - len(r)})", f"Случаев NEUTV: {sv['neutv_klyuchej']} (не вошло по полям {sv['neutv_ne_voshlo_po_polyam']})",
         f"  заменено вторым проходом: {sv['neutv_zameneno_vtorym']}; не случай: {sv['neutv_ne_sluchaj']}", f"  добавлено вторым проходом: {sv['neutv_dobavleno_vtorym']}; снято как дубль: {sv['neutv_snyato_kak_dubl']}", f"Событий фактов: {sv['sobytij_fakty']}; решений в Дс: {sv['sobytij_ds']}"]
    return blok(L)


def b_pokrytie(p: pd.DataFrame) -> str:
    x = p[(p["god"] == 0) & (p["gruppa"] == "есть строка факта")]
    return blok(["Доля суммы g² со строкой факта (2017–2025):"] + [f"  {('горизонт h%d' % r.h) if r.schet == 'gorizont' else 'любой горизонт':<18}{100 * r.dolya_g2:6.2f} %  ({r.n_s_strokoj} соб.)" for r in x.itertuples()])


def b_lestnica(l: pd.DataFrame) -> str:
    L = []
    for per, nm in PERIODY:
        L.append(f"{nm}: h1 / h5 / h22 (М17)")
        for r in l[l["period"] == per].groupby("ryad", sort=False):
            v = r[1].sort_values("h")
            L.append(f"  {IMENA[r[0]]:<7}{v['n_dr'].iloc[0]:>3}  " + " ".join(f"{x:.6f}" for x in v["m17"]))
    return blok(L)


def b_znach(z: pd.DataFrame) -> str:
    L = ["p против HAR-J, full, двусторонний (HLN):"]
    for im in ("G19d", "G19r", "G19r_p", "G19r_zh", "S19d", "S19r"):
        v = z[(z["pravilo"] == im) & (z["period"] == "full") & (z["baza"] == "HAR-J")].sort_values("h")
        L.append(f"  {IMENA[im]:<7}" + " ".join(f"{p:.5f}" for p in v["p2"]) + "  h22 HLN " + f"{v['p2_hln'].iloc[2]:.4f}")
    L += ["Попарно (плюс — первая лучше), p двусторонний:"]
    for pr in ("G19r_vs_G19d", "G19r_vs_G19r_p"):
        for per, nm in PERIODY:
            v = z[(z["pravilo"] == pr) & (z["period"] == per)].sort_values("h")
            L.append(f"  {pr.replace('G19r_vs_G19r_p', 'Г19р/Г19р-п').replace('G19r_vs_G19d', 'Г19р/Г19д')} {nm:<9}" + " ".join(f"{p:.4f}" for p in v["p2"]))
    return blok(L)


def b_hrupkost(h: pd.DataFrame) -> str:
    b = h[h["vid"] == "bez_rekomendacij"]
    L = ["h22 full, p против HAR-J у Г19р без k крупнейших:"] + [f"  k={int(r.k)}  p2 {r.p2:.5f}  HLN {r.p2_hln:.5f}  М17 {r.m17:.6f}" for r in b.itertuples()]
    L += ["  исключены:"] + [f"    {x}" for x in b[b["k"] == 3]["isklyucheny"].iloc[0].split("; ")]
    L += ["Рекомендации с выигрышем / проигрышем, три крупнейших:"] + [f"  h{int(r.h)}: {int(r.n_vyigrysh)} / {int(r.n_proigrysh)}, доля {100 * r.dolya_top3:.1f} %" for r in h[h["vid"] == "sostav"].itertuples()]
    return blok(L)


def b_proigrysh(rek: pd.DataFrame) -> str:
    """Рекомендации, у которых вклад в М17 на full положителен (проигрыш) хотя бы на одном горизонте."""
    r = rek[(rek["v_rasshirennom"] == "да") & ((rek[[f"vklad_m17_h{h}" for h in GOR]] > 1e-12).any(axis=1))].sort_values("vklad_m17_h22", ascending=False)
    L = ["Вклад в М17, full (плюс — проигрыш), ×1e-5:", "бумага публикация исход      h1    h5   h22"] + [f"{x.ticker:<6}{x.rek_publ} {ISHOD.get(x.ishod, x.ishod):<9}{1e5 * x.vklad_m17_h1:5.1f}{1e5 * x.vklad_m17_h5:6.1f}{1e5 * x.vklad_m17_h22:6.1f}" for x in r.itertuples()]
    return blok(L if len(r) else ["Рекомендаций с проигрышем нет"])


def b_pver(p: pd.DataFrame) -> str:
    L = ["p̂ (n, a) на конец месяца:"]
    for nb, nm in (("prezhnij", "прежний"), ("rasshirennyj", "расширенный"), ("zhestkij", "жёсткий")):
        v = p[p["nabor"] == nb].set_index("mesyac")
        L.append(f"  {nm}: " + " ".join(f"{m[:4]} {v.loc[m, 'phat']:.3f}" for m in ("2017-01", "2020-12", "2022-12", "2025-12")))
        L.append("    n,a: " + " ".join(f"{int(v.loc[m, 'n'])},{int(v.loc[m, 'a'])}" for m in ("2017-01", "2020-12", "2022-12", "2025-12")))
    return blok(L)


def b_prinyatie(k: pd.DataFrame) -> str:
    L = []
    for sl, g in k.groupby("sloj", sort=False):
        L.append(f"{sl}: {g['prinyat'].iloc[0]}")
        L += [f"  {x}" for x in textwrap.wrap(str(g["prichina"].iloc[0]), 56)]
    return blok(L)


def sobrat(out_t, stupen: str) -> str:
    """Числа ступени: все блоки; шесть чисел и планки — `krug19_ab_tabl.shest_chisel` (импорт внутри — таблицы читают этот модуль)."""
    from . import krug19_ab_tabl as T
    t = lambda n: tab(out_t, n, stupen)
    rek = t("REKOMENDACII_AB")
    sek = [("Состав набора", b_sostav(t("SOSTAV_AB"), rek)), ("Покрытие", b_pokrytie(t("POKRYTIE_AB"))), ("Лестница (шесть чисел, М17)", b_lestnica(t("LESTNICA_AB"))),
           ("Шесть чисел и планки", blok(T.shest_chisel(out_t, stupen, True).split("\n"))), ("Значимость", b_znach(t("ZNACH_AB"))), ("Хрупкость", b_hrupkost(t("HRUPKOST_AB"))), ("Проигрыш", b_proigrysh(rek)),
           ("p̂ во времени", b_pver(t("PVER_AB"))), ("Принятие слоя (К22, У-15)", b_prinyatie(t("KONTROL_AB")[lambda d: (d["h"] == 22) & (d["period"] == "full")]))]
    return "\n\n".join(f"#### {n}\n{b}" for n, b in sek)


def obnovit(out_t, stupen: str) -> None:
    """Подставляет числа ступени между метками `OTCHET_AB.md`; нет меток — дописывает раздел в конец файла."""
    f = out_t / "OTCHET_AB.md"
    txt = f.read_text(encoding="utf-8") if f.exists() else ""
    a, b = f"<!-- CHISLA:{stupen} -->", f"<!-- /CHISLA:{stupen} -->"
    blk = f"{a}\n{sobrat(out_t, stupen)}\n{b}"
    if a in txt and b in txt:
        txt = re.sub(re.escape(a) + r".*?" + re.escape(b), lambda m: blk, txt, flags=re.S)
    else:
        txt += f"\n\n### Числа ступени {stupen}\n{blk}\n"
    f.write_text(txt, encoding="utf-8")
