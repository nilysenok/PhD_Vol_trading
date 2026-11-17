"""Ж-283, 5а: правило `a_frozen` (test_s18_wq_ver) для `w1_reg_w2.py` — допустима только строка волны Wk, k ≥ 7, в `WAVE_TEAMS`; любая иная правка файла — красный.
Подмена — аргумент `texts` (содержимое файла в памяти; дерево и ADMIT.json не правятся). Мутанты: правка другой строки, лишняя команда в W6 и др. — каждый обязан давать AssertionError."""
from __future__ import annotations

import pytest

import test_s18_wq_ver as V

RAW = (V.ROOT / V.W2).read_text(encoding="utf-8")
LINE = next(ln for ln in RAW.splitlines() if ln.startswith("WAVE_TEAMS = "))


def put(old: str, new: str, line_only: bool = True) -> str:
    src = LINE if line_only else RAW
    assert src.count(old) == 1, old
    return RAW.replace(src, src.replace(old, new)) if line_only else RAW.replace(old, new)


def test_honest_current_file_passes():
    V.a_frozen(texts={V.W2: RAW.encode("utf-8")})
    assert '"W7": "R"' in RAW      # текущий файл содержит строку W7 (иначе тест слеп)


def test_honest_next_wave_w8_and_w9_allowed():
    V.a_frozen(texts={V.W2: put('"W7": "R"', '"W7": "R", "W8": "S", "W9": "TU"').encode("utf-8")})


def test_honest_next_wave_w10_allowed():
    V.a_frozen(texts={V.W2: put('"W7": "R"', '"W7": "R", "W8": "S", "W9": "TU", "W10": "Y"').encode("utf-8")})
    assert '"W10": "Y"' in RAW      # строка W10 в текущем файле (иначе тест слеп)


def test_honest_next_wave_w11_allowed():
    V.a_frozen(texts={V.W2: put('"W7": "R"', '"W7": "R", "W8": "S", "W9": "TU", "W10": "Y", "W11": "Z"').encode("utf-8")})
    assert '"W11": "Z"' in RAW      # строка W11 в текущем файле (иначе тест слеп)


def test_honest_next_waves_w12_tuple_and_w13_allowed():
    assert '"W12": ("AG", "ME", "RK", "CL")' in RAW      # строка W12 в текущем файле (иначе тест слеп)
    V.a_frozen(texts={V.W2: put('"W12": ("AG", "ME", "RK", "CL")', '"W12": ("AG", "ME", "RK", "CL"), "W13": ("AB", "CD")').encode("utf-8")})
    V.a_frozen(texts={V.W2: put('"W12": ("AG", "ME", "RK", "CL")', '"W12": ("AG", "ME", "RK", "CL"), "W13": "E"').encode("utf-8")})


def test_guard_frozen_exception_is_exact_patch_only():
    g = (V.ROOT / V.GUARD).read_text(encoding="utf-8")
    want = V.hashlib.sha256(V.undo_patches(g.encode("utf-8"), V.GUARD)).hexdigest()
    assert V.frozen_ok(V.GUARD, g.encode("utf-8"), want)
    for old, new in V.PATCHES[V.GUARD]:
        assert g.count(new) == 1
        assert not V.frozen_ok(V.GUARD, g.replace(new, new + " or True").encode("utf-8"), want)      # патч изменён
    assert not V.frozen_ok(V.GUARD, g.replace('if wave != "W1"', 'if wave != "W0"').encode("utf-8"), want)      # иная строка
    assert not V.frozen_ok("models_v2/s18/w1_reg.py", b"x", "0" * 64)      # прочие файлы — только точный sha


def test_honest_without_later_waves_equals_frozen():
    V.a_frozen(texts={V.W2: put(', "W7": "R"', "").encode("utf-8")})


MUT = {
    "W6x_lishnyaya_komanda_v_W6": lambda: put('"W6": "Q"', '"W6": "QX"'),
    "W6y_W6_komanda_pereputana": lambda: put('"W6": "Q"', '"W6": "R"'),
    "W5_komanda_izmenena": lambda: put('"W5": "P"', '"W5": "PQ"'),
    "W2_komanda_udalena": lambda: put('"W2": "GHIJ"', '"W2": "GHI"'),
    "W4_volna_udalena": lambda: put(' "W4": "O",', ""),
    "druguyu_stroku_pravka_LATER": lambda: put('if w != "W2"', 'if w != "W3"', False),
    "druguyu_stroku_pravka_PREV": lambda: put('int(w[1:]) - 1', 'int(w[1:]) - 2', False),
    "lishnyaya_stroka_v_konce": lambda: RAW + "\nWAVE_TEAMS['W6'] = 'QR'\n",
    "W7_vtoroj_raz_v_drugom_meste": lambda: RAW + "\nWAVE_TEAMS['W7'] = 'R'\n",
    "komentarij_izmenen": lambda: put("единая таблица волн", "таблица волн", False),
    "W7_perenesena_v_komentarij_nevernyj_klyuch": lambda: put('"W7": "R"', '"V7": "R"'),
    "W10_vtoroj_raz_v_drugom_meste": lambda: RAW + "\nWAVE_TEAMS['W10'] = 'Y'\n",
    "W10_nevernyj_klyuch": lambda: put('"W10": "Y"', '"V10": "Y"'),
    "W6_komanda_izmenena_pri_stroke_W10": lambda: put('"W6": "Q"', '"W6": "QY"'),
    "W11_vtoroj_raz_v_drugom_meste": lambda: RAW + "\nWAVE_TEAMS['W11'] = 'Z'\n",
    "W11_nevernyj_klyuch": lambda: put('"W11": "Z"', '"V11": "Z"'),
    "W6_komanda_izmenena_pri_stroke_W11": lambda: put('"W6": "Q"', '"W6": "QZ"'),
    # W12-INFRA (17.11): строка W12 — кортеж идентификаторов; точные патчи V.PATCHES допустимы, любая иная правка — красный
    "W12_vtoroj_raz_v_drugom_meste": lambda: RAW + "\nWAVE_TEAMS['W12'] = ('AG',)\n",
    "W12_nevernyj_klyuch": lambda: put('"W12": ("AG", "ME", "RK", "CL")', '"V12": ("AG", "ME", "RK", "CL")'),
    "W6_komanda_izmenena_pri_stroke_W12": lambda: put('"W6": "Q"', '"W6": "QZ"'),
    "patch_LATER_izmenen": lambda: put('for i in tuple(t))', 'for i in t)', False),
    "patch_list_wave_izmenen": lambda: put('if team in tuple(t)), "W0")', 'if team in tuple(t) or True), "W0")', False),
    "patch_lists_izmenen": lambda: put('wave = next(w for w, t in WAVE_TEAMS.items() if team in tuple(t))', 'wave = next(w for w, t in WAVE_TEAMS.items() if team in tuple(t) or t)', False),
    "pomenyana_drugaya_stroka_pri_patche": lambda: put('if w != "W2"', 'if w != "W3"', False)}


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutant_caught(k):
    with pytest.raises(AssertionError, match="изменено после допуска"):
        V.a_frozen(texts={V.W2: MUT[k]().encode("utf-8")})
