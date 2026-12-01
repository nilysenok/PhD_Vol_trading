"""Входы листа: пути и первые 16 знаков sha256 из задания (`2026-12-01_gl3v_k11_cyc.md`, «Входы»); источники циклов."""
from __future__ import annotations

from .src import P, Src, fix_closed

# путь от docs/otchety/gl3v/ -> sha256[:16] (из задания)
SHA = {
    "REESTR.csv": "8279285139cf7d85", "VERIFY_STATUS_ITOG.csv": "de890793b619d04c", "OTCHET_R12.md": "949b6843f0a93278",
    "FIX/FIX_h1.json": "58f03e31ab5a287b", "FIX/FIX_h5.json": "8fcb7adedf57e223", "FIX/FIX_h22.json": "e1a39fa1f78a1a4d",
    "T4/ABL/ABL.md": "d9d6745b61c58112", "T4/ABL/ABL_TABLE.csv": "67240c157780064c", "T4/ABL/ABL_CARD.md": "00c6f8af2fa7e539",
    "T4/C0/C0_DEV.md": "2eb7406693e73640",
    "T4/C1/C1_DEV.md": "1d6d7ff6856b2473", "T4/C1/C1_R1.csv": "c3b87b48050b3cd1", "T4/C1/C1_R2_R1.csv": "0a57252672c8a489",
    "T4/C2/C2_DEV.md": "61778e4bfa8c0ecb", "T4/C2/C2H_DEV.md": "b8f145e5d68c07ba", "T4/C2/C2H1_R1.csv": "4f6096cee8c4dee7",
    "T4/C2/C2H22_R1.csv": "059eb0706f4fa8e6", "T4/C2/C2_R1.csv": "85e6f11cfdfe7cfc",
    "T4/C3/C3_DEV.md": "ee0a0259da25c97d", "T4/C3/C3_R1.csv": "7e6381f0ba1946a6",
    "T4/C4/C4_DEV.md": "986ff1e290008cec", "T4/C4/C4_R1.csv": "34849db2d973b472",
    "T4/C5/C5_DEV.md": "6a951aeb779c3c3b", "T4/C5/C5_R1.csv": "34c8cce6e342537a",
    "T4/C6/C6_DEV.md": "162a7a4791af6b0d", "T4/C6/C6_R1.csv": "b36ea27bed0f5c4e",
    "T4/C7/C7_DEV.md": "34bf17fe62510c1b", "T4/C7/C7_R1.csv": "0acf3bfdbca28790",
    "T4/C8/C8_DEV.md": "72c7d22818a1e98d", "T4/C8/C8_R1.csv": "4dc729887a8e957e",
    "T4/C9/C9_DEV.md": "05a26860072f4163", "T4/C9/C9_R1.csv": "8315b07ab1bdd461",
    "T4/C10/C10_DEV.md": "c08c927675b56b3d", "T4/C10/C10_R1.csv": "cc4528bca3737a09",
    "T4/C11/A/C11A_DEV.md": "4dc602d807b771ad", "T4/C11/A/C11A_R1.csv": "b10e3c80a1720d4d",
    "T4/C11/V1/C11V1_DEV.md": "2ce10ba836d6de2c", "T4/C11/V1/C11V1_R1.csv": "816399fd421b4c1e", "T4/C11/B/C11B_G.md": "fc875fd545206de7",
    "T4/C12/C12_DEV.md": "2ded5c74ae8996a0", "T4/C12/C12_DEV_V2.md": "4a77afd6392ab446", "T4/C12/C12_R1.csv": "03bb1c76d176d372",
    "T4/C13/ARH13.md": "075774da26b5bb80", "T4/C13/C13_CARD.md": "83daeadd7d229487",
    "T3/C14/C14_DEV.md": "a466b46da67f34f3", "T3/C14/C14_DECISIONS.json": "30d7437e5bc53f4b", "T3/C15/C15_DEV.md": "9e0a3f738e9d10a0",
}
# читаются, но sha в задании не заданы (печатаются в отчёте листа)
EXTRA = ["T4/C11/V2/ARH11_V2.md", "T4/C11/V2/C11_CARD_h22_V2.md", "T4/C11/V2/C11V2_G.md",
         "T4/C7/C7_FULL_STATS.csv", "T4/C8/C8_FULL_STATS.csv", "T4/C9/C9_FULL_STATS.csv", "T4/C10/C10_FULL_STATS.csv"]
# циклы гибрида -> источник (минимум один файл на цикл; C14, C15 — LightGBM)
CYCLE_SRC = {0: ["T4/C0/C0_DEV.md"], 1: ["T4/C1/C1_R1.csv", "T4/C1/C1_DEV.md"], 2: ["T4/C2/C2_R1.csv", "T4/C2/C2_DEV.md"],
             3: ["T4/C3/C3_R1.csv"], 4: ["T4/C4/C4_R1.csv"], 5: ["T4/C5/C5_R1.csv"], 6: ["T4/C6/C6_R1.csv"], 7: ["T4/C7/C7_R1.csv"],
             8: ["T4/C8/C8_R1.csv"], 9: ["T4/C9/C9_R1.csv"], 10: ["T4/C10/C10_R1.csv"], 11: ["T4/C11/A/C11A_R1.csv", "T4/C11/V1/C11V1_R1.csv"],
             12: ["T4/C12/C12_R1.csv"], 13: ["T4/C13/ARH13.md"]}
LGB_SRC = {14: ["T3/C14/C14_DEV.md", "T3/C14/C14_DECISIONS.json"], 15: ["T3/C15/C15_DEV.md"]}


# Класс № 178: три входа законно меняются после записи CYC. Живой файл сверять целиком нельзя.
# Дописываемые реестры — хэш своего префикса: (число строк при сборке, sha256[:16] этих строк). У VERIFY_STATUS_ITOG.csv
# последняя строка при сборке (162-я) позже переписана с кавычками, поэтому префикс — 161 строка.
PREFIX = {"REESTR.csv": (6084, "8279285139cf7d85"), "VERIFY_STATUS_ITOG.csv": (161, "17923586e481db84")}
# Перезаписываемый отчёт — архивная копия входа, сохранённая `report --write` (sha копии = SHA из задания).
ARCHIVE_DIR = P + "T4/CYC/arhiv/"
ARCHIVED = ["OTCHET_R12.md"]


def archive_path(rel: str) -> str:
    return ARCHIVE_DIR + rel


def check_one(src: Src, rel: str, want: str) -> str | None:
    """Проблема входа `rel` или None. Дописываемый — по префиксу, перезаписываемый — по архивной копии, прочие — целиком."""
    if rel in PREFIX:
        n, pre = PREFIX[rel]
        if not src.exists(P + rel):
            return f"нет файла {rel}"
        got = src.prefix_sha16(P + rel, n)
        return None if got == pre else f"sha первых {n} строк {rel}: {got} ≠ {pre}"
    if rel in ARCHIVED:
        a = archive_path(rel)
        if not src.exists(a):
            return f"нет архивной копии {a} (нужен report --write)"
        return None if src.sha16(a) == want else f"sha архива {rel}: {src.sha16(a)} ≠ {want}"
    a = fix_closed(P + rel)  # манифесты FIX — по архиву выпуска R12 (класс № 178)
    if not src.exists(a):
        return f"нет файла {a}"
    return None if src.sha16(a) == want else f"sha {a}: {src.sha16(a)} ≠ {want}"


def check(src: Src) -> tuple:
    """(проблемы, строка вывода). Все входы есть, sha совпали; у каждого цикла найден источник."""
    bad = [b for b in (check_one(src, rel, want) for rel, want in SHA.items()) if b]
    for rel in EXTRA:
        if not src.exists(P + rel):
            bad.append(f"нет файла {rel}")
    nh = sum(1 for fs in CYCLE_SRC.values() if all(src.exists(P + f) for f in fs))
    nl = sum(1 for fs in LGB_SRC.values() if all(src.exists(P + f) for f in fs))
    line = f"входы: {'ok' if not bad else 'ОТКАЗ'}; циклов гибрида {nh} из {len(CYCLE_SRC)} (C0–C13); циклов LightGBM {nl} из {len(LGB_SRC)} (C14, C15)"
    return bad, line
