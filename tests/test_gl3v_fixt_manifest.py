"""Р5-FIXT: роли, ссылки решений, прежние выпуски и числа манифестов FIX_h{1,5,22}.json читаются из текущего манифеста и архива; числа сверены независимым пересчётом.
Мутанты — синтетические копии манифеста (ряды и числа не пишутся)."""
from __future__ import annotations

import csv
import json

import gl3v_fixt8_lib as L8
import pytest
import test_gl3v_fixt_lib as FL

ARCH_SHA = {  # sha архивов `FIX/arhiv/`: архив не перезаписывается и не удаляется (дописывается новыми)
    "FIX_h1_5f5e6188.json": "32a0211db116a01e1072a2ba354bf87a6067c83f593d70721abd8ad5599aba49",
    "FIX_h1_c16f76d8.json": "2481d0ded4d08d0b0b8f5936f54822a649698419d2f1ca5de835d5d02b39f5c4",
    "FIX_h1_ca652fca.json": "9255070a6f1db6c7a29b7e63846c3a178201cacf9d3f14e72d46a46379efe07b",
    "FIX_h1_f9c22c68.json": "ffaf4fa3c82e551f4a8dbeb00f493fe64e005e18ce53db8d36523a171bf37588",
    "FIX_h22_5f5e6188.json": "adbc2011967369fbe50e916d285f175af8ced4aff47c12c68f88a3247928a2e6",
    "FIX_h22_c16f76d8.json": "d4e6e08e30d32b13793e883a3af5fb2f2338e8ab993e3d68f90a2f8fb6e42c4a",
    "FIX_h22_ca652fca.json": "8bf1c241b6f99123f03963195386584faee1e9f093b616e03d46b64a18411e6f",
    "FIX_h22_f9c22c68.json": "e0fb76b1c57e6112411299a02d7f34e59e518a348af2895f3d5c4c8efb1c92fb",
    "FIX_h5_5f5e6188.json": "3e02331d5c3571155a86329e48733b146d51bb06207f40336802790c01e5241e",
    "FIX_h5_c16f76d8.json": "9f04be5fa4452d6bb2b7bda6db4fab19fec4d9fbaccabe15f22d353d8f2481e1",
    "FIX_h5_cb783044.json": "a0df83eed214c6d9bfcfd24e6dc01828aa298a47e1d8b414176f81e31d58ed4f",
    "FIX_h5_f9c22c68.json": "0cbdf4b286549711b9c4a220e349b5ff13f61e249ab437fb8d90393644f14a20",
    # выпуск R6 (до канала гибрида R7), заархивирован при выпуске R7 (Р5-FIXR7): имя — commit действующего манифеста R7
    "FIX_h1_e62e88e7.json": "47396bbd794ce3157e9596ef6ca8e973dc74ba6db1186cd46d103adfd5c1ab92",
    "FIX_h5_e62e88e7.json": "8bb9930b3eb503a7c915f477143dc1d6ff813fd47fe5ec530bf3ff9ed8a39ae1",
    "FIX_h22_e62e88e7.json": "1a8def546670c757eed09c37f4264ec529c8b49fe664f0b585b6b6842ccbda78",
    # выпуск R8 (архив при заморозке R9, имя — коммит манифеста R9) и выпуск R9 (архив при заморозке R10, имя — коммит манифеста R10, `af412bcc`)
    "FIX_h1_5c425631.json": "32463d11e2aa352c7ce889936f357e42a4af7ac4e37541dd12ee09516f81247d",
    "FIX_h5_5c425631.json": "654638e1f04533bfed37750b284e1fc0dd7cc8332305915c65150e25f5d8d59d",
    "FIX_h22_5c425631.json": "02c0cc438a54a480169f2631690a72bfc604cba47b78d6f8a26025cd44dc6b73",
    "FIX_h1_af412bcc.json": "9f761eeae9878e9d2ab75519606e7ae4c3f5a1cc807a5bd054403cad5c2a256d",
    "FIX_h5_af412bcc.json": "35c52317727f3eac027e1942e0e260be236001c7390b2ad530a26ba8848d0cdb",
    "FIX_h22_af412bcc.json": "5baf123292c61ed530fa997659d8a455683cc171b083d1d8d2dfd6514d46302a",
}
ARCHIVES = sorted(p for p in FL.ARH.glob("FIX_h*_*.json"))


def vs(h: int) -> list:
    return FL.load(h)["versions"]


def find(versions: list, sid: str, kl: str | None = None) -> dict:
    return next(v for v in versions if v["series_id"] == sid and (kl is None or v["kl"] == kl))


def archive_problems(directory) -> list:
    bad = [f"{n}: нет в архиве" for n in ARCH_SHA if not (directory / n).exists()]
    return bad + [f"{n}: перезаписан" for n, s in ARCH_SHA.items() if (directory / n).exists() and FL.sha(directory / n) != s]


# ---- роли ----
@pytest.mark.parametrize("h", FL.HS)
def test_live_roles_are_consistent_and_not_on_har_rv(h):
    assert FL.role_problems(vs(h), FL.prev(h)["versions"], exception_92=L8.release(h) < 10) == []  # с R10 исключения нет ((126))
    assert FL.moved_out_problems(FL.prev(h)["versions"], vs(h)) == []
    assert all(not v["r4"]["roles"] and not v["recommended"] for v in vs(h) if FL.is_control(v))


def test_har_j_roles_h1_h5_are_not_controls_and_controls_exist():
    """(101), (107): роли HAR-J h1/h5 — не строки контроля HAR-RV; контролей в манифесте есть (прежние простые не удалены)."""
    for h in (1, 5):
        ctrl = {v["series_id"] for v in vs(h) if FL.is_control(v)}
        har = [v for v in vs(h) if v["model"] == "HAR-J" and v["r4"]["roles"]]
        assert ctrl and har and not ({v["series_id"] for v in har} & ctrl), h


def rec_of(versions: list, model: str = "HAR-J") -> dict:
    """Рекомендованная версия модели действующего выпуска (R7: T1S4.h1.R1; R8: T1S5.h1.Z.K1E1) — по роли, не по id (Р7-T8)."""
    return next(v for v in versions if v["model"] == model and v["recommended"] and not FL.is_control(v))


def ctl_of(versions: list, model: str = "HAR-J") -> dict:
    return next(v for v in versions if v["model"] == model and FL.is_control(v))


def test_mutation_role_on_har_rv_is_caught():
    """Мутанты «роль указывает на HAR-RV»: роли перенесены с рекомендованной HAR-J на контроль; контроль объявлен рекомендованным."""
    d = FL.load(1)

    def move(x):
        rec, ctl = rec_of(x["versions"]), ctl_of(x["versions"])
        ctl["r4"]["roles"], ctl["recommended"] = rec["r4"]["roles"], True
        rec["r4"]["roles"], rec["recommended"] = [], False

    assert FL.role_problems(FL.mutate(d, move)["versions"], FL.prev(1)["versions"])
    ctl_only = FL.mutate(d, lambda x: ctl_of(x["versions"]).update(recommended=True))
    assert FL.role_problems(ctl_only["versions"], FL.prev(1)["versions"])


def test_mutation_role_missing_duplicated_or_inconsistent_is_caught():
    d, p = FL.load(1), FL.prev(1)["versions"]
    assert FL.role_problems(FL.mutate(d, lambda x: rec_of(x["versions"])["r4"].update(roles=[]))["versions"], p)  # у HAR-J нет рекомендованной
    assert FL.role_problems(FL.mutate(d, lambda x: rec_of(x["versions"])["r4"].update(roles=["recommended", "simplest"]))["versions"], p)  # порядок и состав
    assert FL.role_problems(FL.mutate(d, lambda x: ctl_of(x["versions"])["r4"].update(roles=["exact"]))["versions"], p)  # две точные


def exact_exceptions(versions_by_h: dict) -> list:
    """(h, модель, id) точных с меткой «(92) п. 3» в решении — читается из манифестов, id не зашиты."""
    return [(h, v["model"], v["series_id"]) for h, vv in versions_by_h.items() for v in vv if "exact" in v["r4"]["roles"] and FL.EXC_92 in v["r4"]["decision"]]


def test_exact_is_most_accurate_by_dev_without_exceptions_from_r10():
    """(126): с R10 точная = наиболее точная по dev среди версий модели с числом dev, без исключений; прежние точные h5 живут отдельными строками «прежняя точная» без ролей.
    Закрытый R9 — по своему архиву: у него два объявленных исключения h5 ((125) Б1: HAR-J FINAL, XGBoost `T2U.Kv.r2`)."""
    if L8.release(1) < 10:
        pytest.skip("действующий выпуск до R10: исключения (92) п. 3 ещё в манифесте (R9, (125) Б1)")
    r9 = {h: FL.chain(h, 9)["versions"] for h in FL.HS}
    assert exact_exceptions(r9) == [(5, "HAR-J", "T1-FULL-FINAL"), (5, "XGBoost", "T2U.Kv.r2")]  # архив R9 не переписан
    assert exact_exceptions({h: vs(h) for h in FL.HS}) == []
    for h in FL.HS:
        for m in {v["model"] for v in vs(h)}:
            mine = [v for v in vs(h) if v["model"] == m and not FL.is_control(v) and v["numbers"].get("m17_dev") is not None]
            ex = [v for v in mine if "exact" in v["r4"]["roles"]]
            assert len(ex) == 1 and ex[0]["numbers"]["m17_dev"] <= min(v["numbers"]["m17_dev"] for v in mine) + 1e-12, (h, m)
            old = [v["series_id"] for v in r9[h] if v["model"] == m and "exact" in v["r4"]["roles"]]
            for sid in old:  # вытесненная точная R9 сохранена строкой без ролей, помеченной «прежняя точная»
                if sid != ex[0]["series_id"]:
                    row = next(v for v in vs(h) if v["series_id"] == sid and v["model"] == m)
                    assert row["r4"]["roles"] == [] and not row["recommended"] and row["role"].startswith("extra:прежняя точная"), (h, m, sid)


def test_mutation_exact_not_most_accurate_is_caught():
    d, p = FL.load(1), FL.prev(1)["versions"]
    sid1 = next(v["series_id"] for v in d["versions"] if v["model"] == "HAR-J" and "exact" in v["r4"]["roles"])
    worse = FL.mutate(d, lambda x: find(x["versions"], sid1)["numbers"].update(m17_dev=0.9))
    assert FL.role_problems(worse["versions"], p, exception_92=False)
    # мутант R10: роль «точная» h5 возвращена прежней точной (менее точной) вместе с меткой «(92) п. 3» в решении; прежняя точная в архиве R9 есть, но (126) исключение снимает
    d5, p5 = FL.load(5), FL.chain(5, 9)["versions"]

    def back_to_previous(x):
        for m, old_id in (("HAR-J", "T1-FULL-FINAL"), ("XGBoost", "T2U.Kv.r2")):
            new = next(v for v in x["versions"] if v["model"] == m and "exact" in v["r4"]["roles"])
            old = find(x["versions"], old_id)
            assert old["numbers"]["m17_dev"] > new["numbers"]["m17_dev"]  # прежняя точная менее точная (основание (126))
            new["r4"]["roles"], new["role"] = [], "extra:мутант"
            old["r4"]["roles"], old["role"] = ["exact"], "exact"
            old["r4"]["decision"] += " " + FL.EXC_92

    mut = FL.mutate(d5, back_to_previous)
    assert FL.role_problems(mut["versions"], p5) == []  # правила R9 такое исключение принимали бы (метка + прежняя точная в архиве) — поэтому с R10 нужен строгий режим
    bad = FL.role_problems(mut["versions"], p5, exception_92=False)
    assert any("не наиболее точная по dev" in b and "T1-FULL-FINAL" in b for b in bad) and any("T2U.Kv.r2" in b for b in bad)  # метка в решении больше не спасает
    assert FL.role_problems(d5["versions"], p5, exception_92=False) == []  # честный R10 чист


# ---- ссылки решений и статус проверки ----
@pytest.mark.parametrize("h", FL.HS)
def test_every_version_has_decision_reference_and_honest_status(h):
    assert L8.decision_problems(vs(h), FL.prev(h)["versions"]) == []  # Р7-T8: новая версия «воспроизведено» — только при существующем отчёте проверки с её id


def new_items(docs: dict, prevs: dict) -> list:
    """Новое в выпуске против прежнего (архив): версии, которых там нет, и блок `hybrid` (R7), которого там нет или с другим id: (вид, id, статус проверки)."""
    out = []
    for h, d in docs.items():
        old = {FL.key(o) for o in prevs[h]["versions"]}
        out += [("версия", v["series_id"], v["verify"]["required"]["status"]) for v in d["versions"] if FL.key(v) not in old]
        hb = d.get("hybrid")
        if hb and (prevs[h].get("hybrid") or {}).get("id") != hb["id"]:
            out.append(("гибрид", hb["id"], hb["verify"]["status"]))
    return out


def pending_problems(items: list, verify_file_exists: bool, backed: frozenset = frozenset()) -> list:
    """Новое ждёт проверки (106), пока нет отчёта проверяющего `VERIFY_R<выпуск>.md`; версия, у которой есть собственный отчёт проверки с её id (`backed`: VERIFY_B6 / S5 / C8 до заморозки R8),
    вправе иметь иной статус; потом статус обновляет координатор — тогда тест ничего не требует."""
    return [] if verify_file_exists else [f"{k} {i}: статус «{s}»" for k, i, s in items if not s.startswith("ждёт проверки") and i not in backed]


def test_new_versions_of_release_are_not_marked_reproduced():
    """Новое в выпуске (версии не из прежнего выпуска и блок `hybrid`, (109)) ждёт проверки (106), пока нет `VERIFY_R<выпуск>.md`; ожидание — из манифеста и архива."""
    docs, prevs = {h: FL.load(h) for h in FL.HS}, {h: FL.prev(h) for h in FL.HS}
    items = new_items(docs, prevs)
    # блок гибрида есть у каждого h; «новым» он считается только при другом id против архива (R7: канал h5; R8: каналы C8; R12: id канала не менялся — новое только версии UPR8)
    assert all(d.get("hybrid") for d in docs.values())
    assert [k for k, i, _ in items if k == "гибрид"] == [("гибрид") for h, d in docs.items() if (prevs[h].get("hybrid") or {}).get("id") != d["hybrid"]["id"]]
    assert items, "новое в выпуске есть всегда (версия или блок): иначе проверка пуста"
    backed = frozenset(v["series_id"] for d in docs.values() for v in d["versions"] if L8.backed(v)) | frozenset(d["hybrid"]["id"] for d in docs.values() if d.get("hybrid") and L8.backed_block(d["hybrid"]))
    assert pending_problems(items, (FL.ROOT / f"docs/otchety/gl3v/VERIFY_R{docs[5]['release']}.md").exists(), backed) == []  # статус не «ждёт проверки» — только при строках реестра вердиктов (для канала гибрида C8 — VERIFY_C8)


def test_mutation_new_item_marked_reproduced_is_caught():
    """Мутанты: гибрид h5 помечен «воспроизведено» до проверки; новая версия (прежнего выпуска нет в архиве) — так же."""
    docs, prevs = {h: FL.load(h) for h in FL.HS}, {h: FL.prev(h) for h in FL.HS}
    fake = {h: FL.mutate(d, lambda x: x["hybrid"]["verify"].update(status="воспроизведено") if x.get("hybrid") else None) for h, d in docs.items()}
    assert pending_problems(new_items(fake, prevs), False)
    no_hyb = {h: dict(p, hybrid=None) for h, p in prevs.items()}  # прежнего блока гибрида нет (как R7): гибрид — новое, и «воспроизведено» без проверки ловится
    assert any(k == "гибрид" for k, _, _ in new_items(docs, no_hyb))
    assert any(p.startswith("гибрид") for p in pending_problems(new_items(fake, no_hyb), False))
    no_prev = {h: dict(p, versions=[v for v in p["versions"] if v["series_id"] != docs[h]["versions"][0]["series_id"]]) for h, p in prevs.items()}
    bad = FL.mutate(docs[1], lambda x: x["versions"][0]["verify"]["required"].update(status="воспроизведено"))
    assert pending_problems(new_items({1: bad}, {1: no_prev[1]}), False)
    assert pending_problems(new_items({1: bad}, {1: no_prev[1]}), True) == []  # отчёт проверяющего есть — статус вправе измениться


def test_mutation_status_and_decision_reference_are_caught():
    d, p = FL.load(1), FL.prev(1)["versions"]
    fake = FL.mutate(d, lambda x: rec_of(x["versions"])["verify"]["required"].update(status="воспроизведено", refs=["прежняя проверка"]))
    assert any("новая версия" in b or "без ссылки" in b for b in L8.decision_problems(fake["versions"], p))
    no_ref = FL.mutate(d, lambda x: ctl_of(x["versions"])["r4"].update(decision="прежняя простая"))
    assert any("нет ссылки" in b for b in L8.decision_problems(no_ref["versions"], p))
    empty = FL.mutate(d, lambda x: ctl_of(x["versions"])["r4"].update(decision=""))
    assert L8.decision_problems(empty["versions"], p)


# ---- прежние выпуски и архив ----
def test_archives_pinned_and_mutation_overwrite_is_caught(tmp_path):
    assert archive_problems(FL.ARH) == []
    assert {p.name for p in ARCHIVES} >= set(ARCH_SHA)  # дописываются, не удаляются
    for n in ARCH_SHA:
        (tmp_path / n).write_bytes((FL.ARH / n).read_bytes())
    assert archive_problems(tmp_path) == []
    (tmp_path / "FIX_h5_5f5e6188.json").write_bytes((FL.ARH / "FIX_h5_5f5e6188.json").read_bytes() + b" ")  # мутант: архив перезаписан
    assert archive_problems(tmp_path) == ["FIX_h5_5f5e6188.json: перезаписан"]
    (tmp_path / "FIX_h1_ca652fca.json").unlink()  # мутант: архив удалён
    assert len(archive_problems(tmp_path)) == 2


@pytest.mark.parametrize("p", ARCHIVES, ids=lambda p: p.name)
def test_reissue_keeps_old_series_and_numbers_bitwise(p):
    """Каждая строка каждого архивного выпуска есть в действующем манифесте с теми же sha рядов и числами; у прежнего выпуска ряды совпадают целиком."""
    h = int(p.name.split("_")[1][1:])
    old = json.loads(p.read_text(encoding="utf-8"))["versions"]
    strict = p.name == f"FIX_h{h}_{FL.load(h)['commit'][:8]}.json"
    assert FL.reissue_problems(old, vs(h), strict=strict) == []


def test_mutation_reissue_changes_are_caught():
    old = FL.prev(5)["versions"]
    d = FL.load(5)
    assert FL.reissue_problems(old, FL.mutate(d, lambda x: find(x["versions"], "T2S2.D1")["numbers"].update(m17_full=0.5))["versions"])
    assert FL.reissue_problems(old, FL.mutate(d, lambda x: x["versions"].pop(0))["versions"])
    assert FL.reissue_problems(old, FL.mutate(d, lambda x: find(x["versions"], "T2S2.D1")["series"].update({f: "0" * 64 for f in find(x["versions"], "T2S2.D1")["series"]}))["versions"], strict=False)


# ---- числа манифеста и независимый пересчёт ----
@pytest.mark.parametrize("h", FL.HS)
def test_role_version_numbers_equal_independent_recompute(h):
    bad, done = FL.number_problems(vs(h))
    assert bad == [] and done, (h, done)
    if h in (1, 5):  # рекомендованная HAR-J (по роли: R7 — T1S4.*, R8 h1 — T1S5.*) проверена независимо
        rec = rec_of(vs(h))
        assert (rec["series_id"], rec["kl"]) in done, (rec["series_id"], done)


def test_mutation_manifest_number_differs_from_series_is_caught():
    d = FL.load(1)
    shifted = FL.mutate(d, lambda x: rec_of(x["versions"])["numbers"].update(m17_full=rec_of(x["versions"])["numbers"]["m17_full"] + 1e-3))
    assert FL.number_problems(shifted["versions"])[0]
    other = find(vs(1), "T3c5.F2f")["series"]  # ряд другой версии подставлен под рекомендованную HAR-J: число манифеста ≠ ряду
    swapped = FL.mutate(d, lambda x: rec_of(x["versions"]).update(series=dict(other)))
    assert FL.number_problems(swapped["versions"])[0]


def test_independent_recompute_known_answer(tmp_path):
    """Известный ответ: 17 бумаг, 2017–2018, f = 2·rv даёт QLIKE 0,5 − ln 0,5 − 1 = ln 2 − 0,5 у каждой строки; сдвиг f на знак ломает число."""
    import numpy as np
    import pandas as pd

    dates = pd.to_datetime(["2017-03-01", "2018-03-01"])
    rows = [(d, f"T{i:02d}", 1.0, 2.0) for i in range(17) for d in dates]
    df = pd.DataFrame(rows, columns=FL.COLS)
    df.to_parquet(tmp_path / "a.full.parquet")
    assert FL.indep_m17(["a.full.parquet"], tmp_path) == pytest.approx(np.log(2) - 0.5, abs=1e-12)
    df.assign(f=0.5).to_parquet(tmp_path / "b.full.parquet")  # r = 2: 2 − ln 2 − 1
    assert FL.indep_m17(["b.full.parquet"], tmp_path) == pytest.approx(1 - np.log(2), abs=1e-12)
    df.assign(date=pd.to_datetime("2019-01-01")).to_parquet(tmp_path / "c.full.parquet")  # не покрывает 2017 — не годится
    assert FL.indep_m17(["c.full.parquet"], tmp_path) is None


# ---- научная половина матрицы COV, независимо от готовности по реестру проверки ----
def goal(m: str, h: int) -> float:
    with open(FL.ROOT / "docs/otchety/gl3v/SVOD/TSELI.csv", encoding="utf-8", newline="") as f:
        return float(next(r for r in csv.DictReader(f) if r["модель"] == m and int(r["h"]) == h)["цель Ж-312"])


def achieved_count(scale: float = 1.0) -> int:
    n = 0
    for h in FL.HS:
        for m in ("HAR-J", "XGBoost", "LightGBM"):
            rec = [v for v in vs(h) if v["model"] == m and v["recommended"] and not FL.is_control(v)]
            assert len(rec) == 1, (m, h)
            n += rec[0]["numbers"]["m17_full"] * scale <= goal(m, h)
    return n


def hybrid_achieved() -> int:
    """Достигнутые цели гибрида: блок `hybrid` манифеста (число full ≤ цели «Гибрид, h»); где блока нет (R7: h1, h22 — прежний канал/резерв, в достижения не входит) — 0."""
    return sum(1 for h in FL.HS if L8.hybrid(h) and L8.hybrid(h)["numbers"]["m17_full"] <= goal("Гибрид", h))


def test_matrix_scientific_goal_half_equals_independent_count(monkeypatch):
    """Научная цель в матрице (п. 3.7) не зависит от статуса проверки таблицы: «самостоятельные модели: N из 9» = число рекомендованных версий с М17 full ≤ цели."""
    from models_v2.gl3v.cov import cells as C, matrix as M, src

    cs = C.build()
    text = {r[M.HEAD[1]]: r for r in M.build(src.ROOT, cs)}["Таблица 3.7"][M.HEAD[9]]
    assert f"самостоятельные модели: {achieved_count()} из 9" in text and f"гибрид: {hybrid_achieved()} из 3" in text
    assert achieved_count(scale=10.0) != achieved_count()  # мутант независимого счёта (числа завышены) даёт другое — сверка чувствительна
    import dataclasses

    worse = [dataclasses.replace(c, achieved=False) if (c.model, c.h) == ("HAR-J", 1) else c for c in cs]  # мутант: достигнутая цель не засчитана
    text2 = {r[M.HEAD[1]]: r for r in M.build(src.ROOT, worse)}["Таблица 3.7"][M.HEAD[9]]
    assert f"самостоятельные модели: {achieved_count()} из 9" not in text2
