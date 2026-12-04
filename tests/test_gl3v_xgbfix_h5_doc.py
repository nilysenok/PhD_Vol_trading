"""Лист H5: документы пакета собираются только из csv; формулировки «лучше / хуже» по знаку и p; мутанты — копия модуля во временном каталоге теста."""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest

from models_v2.gl3v.xgbfix import h5_calc as C, h5_doc as D, h5_main as M

SRC = Path(D.__file__)
HAVE = (C.OUT / "h5_windows.csv").exists()
need = pytest.mark.skipif(not HAVE, reason="csv пакета ещё не записаны (`h5_main --write`)")


def load_mut(tmp: Path, old: str, new: str):
    src = SRC.read_text(encoding="utf-8")
    assert old in src, f"мутант не отличается от честного пути: нет фрагмента {old!r}"
    p = tmp / "h5_doc_mut.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("h5_doc_mut", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prop_word(mod) -> bool:
    """Знак и значимость: лучше (p1 мал), хуже (p обр. мал), иначе «не значимо» с численным знаком; пустые — «ряда нет»."""
    return (mod.word("-0.5", "0.01", "0.99") == "XL6·К1 лучше (p < 0,05)" and mod.word("0.5", "0.99", "0.01") == "XL6·К1 хуже (p < 0,05)"
            and mod.word("-0.04", "0.40", "0.60") == "различие не значимо; численно XL6·К1 лучше" and mod.word("0.04", "0.60", "0.40") == "различие не значимо; численно XL6·К1 хуже"
            and mod.word("", "", "") == "ряда нет")


def sections(text: str, T: dict) -> dict:
    """Таблицы разделов 3 карточки: {«М17»|«D1»: {версия: [ячейки]}}."""
    out, cur = {}, None
    for ln in text.splitlines():
        if ln in ("**М17**", "**D1**"):
            cur = ln.strip("*")
            out[cur] = {}
        elif cur and ln.startswith("| ") and not ln.startswith("| Версия"):
            c = [x.strip() for x in ln.strip("|").split(" | ")]
            out[cur][c[0]] = c[1:]
        elif cur and ln.startswith("Строк"):
            cur = None
    return out


def prop_sections(mod, T: dict) -> bool:
    got = sections(mod.card(T), T)
    W = T["h5_windows.csv"]
    ws = ("dev", "full", "full_strict", "y2019", "y2022_2025")
    return all(got[lab][mod.NAMES[s]] == [("нет ряда" if D.pick(W, series=s, window=w)["note"] else D.fm(D.pick(W, series=s, window=w)[key])) for w in ws]
               for lab, key in (("М17", "m17"), ("D1", "d1")) for s in D.NNAMES())


def test_fm_sg_and_empty():
    assert D.fm("0.62276") == "0,6228" and D.fm("") == "—" and D.sg("-0.0391") == "-0,039" and D.sg("0.11") == "+0,110"


def test_word_sign_and_significance():
    assert prop_word(D)


def test_mutant_word_uses_wrong_p_is_caught(tmp_path):
    assert not prop_word(load_mut(tmp_path, "if p1 < ALPHA:", "if p_rev < ALPHA:"))


def test_mutant_word_threshold_is_caught(tmp_path):
    assert not prop_word(load_mut(tmp_path, "ALPHA = 0.05", "ALPHA = 0.5"))


def test_mutant_word_sign_flipped_is_caught(tmp_path):
    assert not prop_word(load_mut(tmp_path, '"XL6·К1 лучше" if rel < 0 else "XL6·К1 хуже"', '"XL6·К1 лучше" if rel > 0 else "XL6·К1 хуже"'))


@need
def test_card_sections_take_numbers_from_csv():
    assert prop_sections(D, M.read_tables())


@need
def test_mutant_swapped_m17_and_d1_labels_is_caught(tmp_path):
    m = load_mut(tmp_path, '(("m17", "М17"), ("d1", "D1"))', '(("d1", "М17"), ("m17", "D1"))')
    assert not prop_sections(m, M.read_tables())


@need
def test_substituted_csv_number_reaches_card_and_differs():
    T = M.read_tables()
    T2 = copy.deepcopy(T)
    D.pick(T2["h5_windows.csv"], series="XL6K1", window="full")["m17"] = "0.5555"
    a, b = D.card(T), D.card(T2)
    assert a != b and "0,5555" in b and "0,5555" not in a


@need
def test_disk_documents_equal_render_from_disk_csv():
    """Документы на диске = сборке из csv на диске (половина `--check`; вторая — csv = пересчёт из рядов)."""
    for n, t in D.render(M.read_tables()).items():
        assert (C.OUT / n).read_text(encoding="utf-8") == t, n


@need
def test_markdown_tables_have_equal_cells_in_every_row():
    for n in ("KARTOCHKA_XL6K1.md", "ZAMOROZKA.md"):
        block = []
        for ln in (C.OUT / n).read_text(encoding="utf-8").splitlines() + [""]:
            if ln.startswith("|"):
                block.append(len(re.findall(r"(?<!\\)\|", ln)))
            elif block:
                assert len(set(block)) == 1, f"{n}: в таблице разное число столбцов {sorted(set(block))}"
                block = []


@need
def test_zamorozka_json_matches_csv_and_manifest():
    z = json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    T = M.read_tables()
    assert z["id"] == "LAD.XG5.XL6.К1" and z["id"].count("К") == 1 and ord(z["id"][-2]) == 0x41A  # «К» кириллическая (U+041A), не латинская
    assert len(z["series"]) == 6 and all(p.endswith(".parquet") and len(s) == 64 for p, s in z["series"].items())  # только parquet; служебные json — отдельным ключом
    assert len(z["series_meta"]) == 6 and all(p.endswith(".json") for p in z["series_meta"]) and z["n_inputs"] == 4 and "numbers_source" in z
    assert z["numbers"]["m17_dev"] == float(D.pick(T["h5_windows.csv"], series="XL6K1", window="dev")["m17"])
    assert z["code_sha_old_equals_manifest"] is True and z["code_sha_ext"] != z["code_sha_old"]
    new = [r for r in z["fix_spec_rows"] if r["source"] == "new"][0]
    assert new["series_id"] == z["id"] and new["role"] == "simple" and new["rec"] == "да"


@need
def test_target_2019_next_to_fact_numbers_from_csv_and_no_evaluative_words():
    """Цель теста 2019 и факт 2019 года (М17 года и пулом) — из csv, рядом; строка «факт 2019 выше / ниже цели на X %» выводится кодом из чисел
    (сверка по независимой формуле; мутант «знак перевёрнут» — `test_gl3v_xgbfix_h5_r2.py`); подмена цели или факта доходит до карточки."""
    T = M.read_tables()
    txt = "\n".join(D.s_target2019(T))
    y = lambda s, k: D.fm(D.pick(T["h5_years.csv"], series=s, window="full", year="2019")[k])  # noqa: E731
    assert D.fm(D.kv(T, "target_test2019"), 3) == "0,385" and "0,385" in txt
    assert y("XL6K1", "m17_year") in txt and y("XL6K1", "loss_pooled") in txt and "Метрика цели в источнике не названа" in txt
    assert not re.search(r"достигн|не достигн|лучше|хуже|выполн|провал", txt)  # без оценки «достигнута / провал»; направление отклонения — только строкой, выведенной из чисел
    for s in ("XL6K1", "I5K1", "D1K1"):
        for k in ("m17_year", "loss_pooled"):
            v, tg = float(D.pick(T["h5_years.csv"], series=s, window="full", year="2019")[k]), float(D.kv(T, "target_test2019"))
            d = 100.0 * (v / tg - 1.0)
            assert f"факт 2019 {'выше' if d > 0 else 'ниже'} цели на {D.fm(abs(d), 1)} %" in txt, (s, k)
    T2 = copy.deepcopy(T)
    D.pick(T2["h5_summary.csv"], key="target_test2019")["value"] = "0.999"
    D.pick(T2["h5_years.csv"], series="XL6K1", window="full", year="2019")["m17_year"] = "0.7777"
    t2 = "\n".join(D.s_target2019(T2))
    assert "0,999" in t2 and "0,7777" in t2 and "0,7777" not in txt
    assert txt in D.card(T)


@need
def test_data_note_depends_on_series_presence_not_on_note_column():
    """Мутант: условие «ряда нет» по непустому `note` (там «справочно») ложно объявило бы ряд D1 отсутствующим; честный путь — по пустому p1."""
    T = M.read_tables()
    ready = T["h5_gotovnost.csv"]
    assert any(r["note"] for r in T["h5_dm.csv"] if r["ref"] == "D1K1") and all(r["p1"] for r in T["h5_dm.csv"] if r["ref"] == "D1K1")
    assert "отсутствуют" not in D.notes_data(T, ready) and "отсутствует" not in D.card(T)
    T2 = copy.deepcopy(T)
    for r in T2["h5_dm.csv"]:
        if r["ref"] == "D1K1":
            r["p1"] = ""
    assert "отсутствуют" in D.notes_data(T2, ready) and "отсутствует" in D.card(T2)


def sec_verify(mod, T: dict) -> str:
    return "\n".join(mod.s_verify(T))


def prop_verify_section(mod, T: dict) -> bool:
    """Раздел «Независимая проверка»: вердикт, sha, «не проверено» и «замечания» — дословно из `h5_verify.csv`; подмена строки csv доходит до текста."""
    V, txt = T["h5_verify.csv"], sec_verify(mod, T)
    by = lambda k: [r["text"] for r in V if r["kind"] == k]  # noqa: E731
    T2 = copy.deepcopy(T)
    nc = next(r for r in T2["h5_verify.csv"] if r["kind"] == "notchecked")
    nc["text"] = "- подменённая строка про непроверенное"
    tab = next(r for r in T2["h5_verify.csv"] if r["kind"] == "table")
    tab["text"] = tab["text"] + " подменённая ячейка"
    t2 = sec_verify(mod, T2)
    return (f"**{by('verdict')[0]}**" in txt and by("sha256")[0] in txt and all(x in txt.splitlines() for x in by("notchecked") + by("remark")) and all(x in txt.splitlines() for x in by("table"))
            and "подменённая строка про непроверенное" in t2 and "подменённая ячейка" in t2 and "подменённая" not in txt and txt.startswith("## 8. Независимая проверка H5"))


@need
def test_verify_section_is_built_from_csv_only():
    assert prop_verify_section(D, M.read_tables())


@need
def test_mutant_verify_section_not_checked_taken_from_remarks_is_caught(tmp_path):
    m = load_mut(tmp_path, 'for r in by("notchecked")', 'for r in by("remark")')
    assert not prop_verify_section(m, M.read_tables())


@need
def test_verify_section_without_file_says_so_and_has_no_verdict():
    T = copy.deepcopy(M.read_tables())
    T["h5_verify.csv"] = [r for r in T["h5_verify.csv"] if r["kind"] in ("file", "sha256")] + [{"kind": "verdict", "section": "", "text": ""}]
    txt = sec_verify(D, T)
    assert "отсутствует или вердикт" in txt and "**" not in txt


@need
def test_closure_section_and_json_come_from_csv_and_three_code_sha_differ():
    T, z = M.read_tables(), json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    txt = "\n".join(D.s_closure(T))
    assert "models_v2/gl3v/t2/core.py" in txt and "models_v2/gl3v/t2/spec.py" in txt and D.kv(T, "x0_order_sha256") in txt and D.kv(T, "xgboost_version") in txt and D.REPRO in txt
    assert len({z["code_sha_old"], z["code_sha_ext"], z["code_sha_closure"]}) == 3 and z["code_sha_closure"] == D.kv(T, "code_sha_closure")
    assert [r["file"] for r in z["code_files_closure"]] == [r["file"] for r in T["h5_closure.csv"]] and z["x0_order"]["sha256"] == D.kv(T, "x0_order_sha256")
    T2 = copy.deepcopy(T)
    D.pick(T2["h5_summary.csv"], key="x0_order_sha256")["value"] = "f" * 64
    assert "f" * 64 in "\n".join(D.s_closure(T2))


@need
def test_status_stub_has_exact_file_name_verdict_and_generator_sha():
    T, z = M.read_tables(), json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    row = next(csv.reader([D.verify_line(T)]))
    sha, verdict = (next(r["text"] for r in T["h5_verify.csv"] if r["kind"] == k) for k in ("sha256", "verdict"))
    assert len(row) == 5 and row[0] == D.ID and row[1] == verdict and row[2] == sha and "docs/plany/xgb/proverki/VERIFY_H5.md" in row[4] and "<" not in row[1] + row[2]
    assert z["verify_status_row"]["вердикт"] == verdict and z["verify_status_row"]["sha256"] == sha and z["verify_status_row"]["объект"] == D.ID
    assert D.verify_line(T) in (C.OUT / "ZAMOROZKA.md").read_text(encoding="utf-8")
    for n in ("ZAMOROZKA.md", "ZAMOROZKA.json", "KARTOCHKA_XL6K1.md"):
        txt = (C.OUT / n).read_text(encoding="utf-8")
        for r in T["h5_verify.csv"]:  # цитаты файла проверки (замечание 4 пересказывает прежнее написание) — дословные, не наши
            txt = txt.replace(r["text"], "")
        assert "VERIFY_h5" not in txt, n


@need
def test_state_section_splits_ready_and_left_by_status():
    ready = M.read_tables()["h5_gotovnost.csv"]
    ln = D.s_state(ready)
    i = ln.index("**Остаётся** (в файлы выпуска этим листом не вносилось; вносит дирижёр основной линии при выпуске):")
    done_txt, left_txt = "\n".join(ln[:i]), "\n".join(ln[i:])
    for r in ready:
        mark = f"- шаг {r['step']}:"
        assert (mark in done_txt) == (r["status"] == "выполнено") and (mark in left_txt) == (r["status"] != "выполнено"), r["step"]
    flipped = [{**r, "status": "выполнено" if r["status"] != "выполнено" else "остаётся"} for r in ready]
    assert "\n".join(D.s_state(flipped)) != "\n".join(ln)


@need
def test_status_line_takes_verdict_and_left_steps_from_csv_not_stale_text(tmp_path):
    """Статус карточки (правка 04.12): вердикт проверки и шаги, остающиеся до заморозки, — из `h5_verify.csv` / `h5_gotovnost.csv`; устаревшее «проверка — отдельным агентом, к этому файлу не относится» запрещено;
    подмена вердикта или статуса шага доходит до строки; без вердикта — «проверка не учтена»; мутант «берёт шаги со статусом выполнено» ловится."""
    T = M.read_tables()
    st = D.status_line(T)
    verdict = next(r["text"] for r in T["h5_verify.csv"] if r["kind"] == "verdict")
    left = [r["step"] for r in T["h5_gotovnost.csv"] if r["status"] != "выполнено"]
    assert f"«{verdict}»" in st and f"шаги {', '.join(left)} " in st and "не относится" not in st
    assert D.card(T).splitlines()[2].startswith(st) and "к этому файлу не относится" not in D.card(T)
    T2 = copy.deepcopy(T)
    for r in T2["h5_verify.csv"]:
        if r["kind"] == "verdict":
            r["text"] = "не воспроизведено"
    assert "«не воспроизведено»" in D.status_line(T2)
    T3 = copy.deepcopy(T)
    T3["h5_verify.csv"] = [r for r in T3["h5_verify.csv"] if r["kind"] != "verdict"]
    assert "не учтена" in D.status_line(T3) and verdict not in D.status_line(T3)
    T4 = copy.deepcopy(T)
    T4["h5_gotovnost.csv"][0]["status"] = "остаётся"
    assert D.status_line(T4) != st
    m = load_mut(tmp_path, 'if r["status"] != "выполнено"]\n    chk', 'if r["status"] == "выполнено"]\n    chk')
    assert m.status_line(T) != st
