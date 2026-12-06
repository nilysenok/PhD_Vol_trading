"""HARJ-PRIL, числа приложения равны источникам: по каждому из восьми файлов — выборочные ячейки против csv пакетов (`ITOG2/`, `OKNO2/`, `CENTR/`, `DEFEKT/`), полная сверка — `pr_chisla`. Мутанты: подмена периода, столбца, горизонта, версии, пары «с / без исключения» —
сборка мутанта обязана отличаться от файла на диске; правка одной ячейки файла — сверка чисел обязана падать."""
from __future__ import annotations

import json
import shutil

import pytest

from models_v2.gl3v.harj_pril import pr_build as B, pr_chisla as C, pr_fmt as F, pr_src as R
from tests.test_gl3v_harj_centr_kit import load_mutant

P = "models_v2.gl3v.harj_pril."


def disk(name: str) -> str:
    return (R.PRIL / name).read_text(encoding="utf-8")


def cell_of(name: str, n: int, row: int, col: int) -> str:
    return F.parse(disk(name))[n]["rows"][row][col]


def test_all_eight_files_numbers_equal_sources():
    ok, lines = C.run()
    assert ok, lines


def test_a_okna_sample_cells_equal_okno2():
    m = R.csv("OKNO2/OKNO2_M17.csv")
    x = m[(m["okno"] == "O2.W36") & (m["period"] == "A") & (m["h"] == 5)].iloc[0]
    a, b = cell_of("P_a_okna.md", 0, 3, 2).split(" ")
    assert F.val(a) == pytest.approx(x["m17"], abs=5e-5) and F.val(b) == pytest.approx(x["otkl_ot_bazy_pct"], abs=0.05)
    dm = R.csv("OKNO2/OKNO2_DM.csv")
    y = dm[(dm["okno"] == "O2.RAS") & (dm["period"] == "A") & (dm["variant"] == "карточка") & (dm["h"] == 1)].iloc[0]
    a, b = cell_of("P_a_okna.md", 4, 6, 1).split(" ")
    assert F.val(a) == pytest.approx(y["dm_hln"], abs=0.005) and F.val(b) == pytest.approx(y["p2_holm"], abs=5e-5) and F.val(a) > 0  # расширяющееся лучше базовой (знак «+»)


def test_b_bumagi_sample():
    b = R.csv("ITOG2/PERIOD_BUMAGI.csv")
    x = b[(b["h"] == 22) & (b["бумага"] == "VTBR")].iloc[0]
    row = next(r for r in F.parse(disk("P_b_bumagi.md"))[2]["rows"] if r[0] == "VTBR")
    assert F.val(row[1]) == pytest.approx(x["до_2025"], abs=5e-5) and F.val(row[2]) == pytest.approx(x["до_03.02.2026"], abs=5e-5)


def test_v_goda_sample_and_2022_is_the_maximum():
    g = R.csv("ITOG2/PERIOD_GODA.csv")
    t = F.parse(disk("P_v_goda.md"))[0]
    row = next(r for r in t["rows"] if r[0] == "2022")
    x = g[(g["h"] == 1) & (g["строка"].astype(str) == "2022")].iloc[0]
    assert F.val(row[1]) == pytest.approx(x["М17"], abs=5e-5) and F.val(row[2]) == pytest.approx(x["пул_строк"], abs=5e-5) and "в 2022 году" in t["conclusions"][0]


def test_g_filtr_sample_shares_and_no_replacement_numbers():
    f = R.csv("ITOG2/PERIOD_FILTR.csv")
    x = f[(f["h"] == 1) & (f["период"] == "до 2025")].iloc[0]
    row = F.parse(disk("P_g_filtr.md"))[0]["rows"][0]
    assert row[0] == "h1 до 2025" and row[2] == str(int(x["замен"])) and F.val(row[3]) == pytest.approx(x["доля_замен_%"], abs=5e-5) and F.val(row[5]) == pytest.approx(x["М17_без_замен_А"], abs=5e-5)
    assert "1,25" in disk("P_g_filtr.md") and "среднее" in disk("P_g_filtr.md")


def test_d_ustojchivost_sample_neighbors_and_drop_one():
    s = R.csv("CENTR/SOSEDI_KANDIDAT.csv").set_index("nomer")
    row = F.parse(disk("P_d_ustojchivost.md"))[0]["rows"][7]
    assert row[0] == "7" and F.val(row[2]) == pytest.approx(s.loc[7, "otkl_full_h1_%"], abs=0.005) and row[5] == "да"
    u = R.csv("ITOG2/USTOJCH_DO2025.csv")
    x = u[(u["фильтр"] == "с фильтром") & (u["исключено"] == "MTLR")].iloc[0]
    r2 = next(r for r in F.parse(disk("P_d_ustojchivost.md"))[3]["rows"] if r[0] == "MTLR")
    assert F.val(r2[4]) == pytest.approx(x["D_%"], abs=5e-4)


def test_e_sravnenie_sample_and_names():
    s = R.csv("ITOG2/PERIOD_SRAVNENIE.csv")
    t = F.parse(disk("P_e_sravnenie.md"))
    assert t[0]["rows"][2][4] == "1,428" and s.iloc[2]["D_до_2025_%"] < 1.4285  # вторая клетка: 1,428 (1,428493), не 1,429
    assert t[0]["rows"][1][4] == "1,99996"
    assert [r[1:] for r in t[4]["rows"]] == [["T1-FULL-FINAL+КЛ1", "T1-FULL-FINAL", "KL1"], ["T1c10.E1+КЛ1", "T1c10.E1", "KL1"], ["UPR8.HJ22.N1", "UPR8.HJ22.N1", "KL0"]]
    assert t[3]["rows"][0][1:3] == ["10", "170"] and t[3]["rows"][1][1:3] == ["7", "119"]


def test_zh_otbor_counters_and_order():
    t = F.parse(disk("P_zh_otbor.md"))
    sch = R.jsn("CENTR/SCHET.json")
    assert t[0]["rows"][-1] == ["16 соседи", "14", "42", "4650", "42", "4527"] and t[0]["rows"][0][1:] == ["—", "330", "330", "207", "207"]
    assert sch["itogo"]["full"] == 4650 and [r[5] for r in t[1]["rows"]] == ["да"] * 5


def test_z_irao_six_numbers_with_and_without():
    sp = json.loads((R.PRIL / "SCHET_SPRAVKA.json").read_text(encoding="utf-8"))
    src = R.csv("ITOG2/PERIOD_CHISLA.csv")
    rows = F.parse(disk("P_z_irao.md"))[2]["rows"]
    s = src[(src["число"] == "full") & (src["h"] == 1)].iloc[0]
    assert F.val(rows[0][1]) == pytest.approx(s["до_2025"], abs=5e-7) and F.val(rows[0][2]) == pytest.approx(sp["без_исключения"]["full"]["1"], abs=5e-7)
    assert all(sp["без_исключения"][k][h] > sp["с_исключением"][k][h] for k in ("full", "t2019") for h in ("1", "5", "22"))
    assert sp["просмотров"] == {"full": 3, "t2019": 3, "в_реестр_отбора": 0}


# --- мутанты: сборка отличается от файла на диске ---------------------------------------------------------------------------------------------------------------------------------------------------
MUT = [("pr_a", 's = m[m["period"] == per]', 's = m[m["period"] == "A"]', "period"),
       ("pr_b", 'F.num(s.loc[t, "до_2025"]), F.num(s.loc[t, "до_03.02.2026"])', 'F.num(s.loc[t, "до_03.02.2026"]), F.num(s.loc[t, "до_2025"])', "col"),
       ("pr_v", 'g[g["h"] == h]', 'g[g["h"] == 1]', "h"),
       ("pr_g", 'str(int(r["прогнозов"]))', 'str(int(r["замен"]))', "filtr"),
       ("pr_d", 'FULL, TEST = [f"otkl_full_h{h}_%" for h in R.H], [f"otkl_test2019_h{h}_%" for h in R.H]', 'TEST, FULL = [f"otkl_full_h{h}_%" for h in R.H], [f"otkl_test2019_h{h}_%" for h in R.H]', "axes"),
       ("pr_e", '"K11.Jl15", 1), ("K15 (2-я)", 2)', '"K11.Jl15", 2), ("K15 (2-я)", 1)', "rows"),
       ("pr_z", 'F.num(w[k][h], 6), F.num(wo[k][h], 6)', 'F.num(wo[k][h], 6), F.num(w[k][h], 6)', "swap"),
       ("pr_zh", '"commit": datetime.fromisoformat(R.git_first_commit(f"CENTR/K{n}/KARTOCHKA.md")).replace(tzinfo=None), "reg": datetime.fromisoformat(reg.min())', '"commit": datetime.fromisoformat(reg.min()), "reg": datetime.fromisoformat(reg.min())', "commit")]


@pytest.mark.parametrize("mod, old, new, tag", MUT)
def test_mutants_change_the_file(mod, old, new, tag):
    m = load_mutant(P + mod, old, new, tag)
    name = next(x.FILE for _, x, _ in B.MODULES if x.__name__.endswith(mod))
    try:
        built = m.build()
    except Exception:  # noqa: BLE001 — мутант, ломающий сборку, тоже пойман
        return
    assert built != disk(name), f"{mod}: мутант {tag} не изменил файл"


def corrupt(tmp_path, monkeypatch, name: str, old: str, new: str) -> None:
    d = tmp_path / "PRIL"
    shutil.copytree(R.PRIL, d)
    p = d / name
    t = p.read_text(encoding="utf-8")
    assert old in t
    p.write_text(t.replace(old, new, 1), encoding="utf-8")
    monkeypatch.setattr(R, "PRIL", d)


@pytest.mark.parametrize("name, old, new, fn", [("P_a_okna.md", "| 1 год | 0,5394 +11,8 |", "| 1 год | 0,5394 −11,8 |", C.a_file), ("P_b_bumagi.md", "| AFLT | 0,4521 |", "| AFLT | 0,4531 |", C.b_file),
                                                ("P_v_goda.md", "| 2022 | 1,3551 |", "| 2022 | 1,3351 |", C.v_file), ("P_g_filtr.md", "| h1 до 2025 | 39492 | 163 |", "| h1 до 2025 | 39492 | 164 |", C.g_file),
                                                ("P_d_ustojchivost.md", "| 7 | +л1 | +0,67 |", "| 7 | +л1 | +0,57 |", C.d_file), ("P_e_sravnenie.md", "| K15 (2-я) | 0,4832 |", "| K15 (2-я) | 0,4932 |", C.e_file),
                                                ("P_zh_otbor.md", "| 16 соседи | 14 | 42 | 4650 |", "| 16 соседи | 14 | 42 | 4651 |", C.zh_file), ("P_z_irao.md", "| h1 full | 0,482459 |", "| h1 full | 0,492459 |", C.z_file)])
def test_changed_cell_is_caught_by_numbers_check(tmp_path, monkeypatch, name, old, new, fn):
    corrupt(tmp_path, monkeypatch, name, old, new)
    assert fn(), f"{name}: правка ячейки не поймана"


def test_changed_file_is_caught_by_rebuild_check(tmp_path, monkeypatch):
    corrupt(tmp_path, monkeypatch, "P_b_bumagi.md", "| AFLT | 0,4521 |", "| AFLT | 0,4522 |")
    ok, lines = B.cmd_check()
    assert not ok and any("P_b_bumagi.md" in x for x in lines)
