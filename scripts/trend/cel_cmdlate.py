"""Т-009, Л45: сводка команд кругов 9–17 для `cel.py` (вынесена из `cel.py`, чтобы файл не превышал 500 строк; поведение прежнее): таблица `--run krugN` и сводные вызовы `check_late` (проверки реестра и документов
кругов 9–17 для `--check`) и `doc_late` (пересборка документов кругов 9–17 для `--doc`). Каждый следующий круг — одна строка здесь."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd9 as C9  # noqa: E402
import cel_cmd10 as C10  # noqa: E402
import cel_cmd11 as C11  # noqa: E402
import cel_cmd12 as C12  # noqa: E402
import cel_cmd13 as C13  # noqa: E402
import cel_cmd14 as C14  # noqa: E402
import cel_cmd15 as C15  # noqa: E402
import cel_cmd16 as C16  # noqa: E402
import cel_cmd17 as C17  # noqa: E402
import cel_cmd18 as C18  # noqa: E402
import cel_cmd19 as C19  # noqa: E402
import cel_cmd20 as C20  # noqa: E402
import cel_cmd21 as C21  # noqa: E402
import cel_cmd22 as C22  # noqa: E402
import cel_cmd23 as C23  # noqa: E402
import cel_cmd24 as C24  # noqa: E402
import cel_cmd25 as C25  # noqa: E402
import cel_cmd26 as C26  # noqa: E402
import cel_cmd27 as C27  # noqa: E402
import cel_cmd28 as C28  # noqa: E402
import cel_cmd29 as C29  # noqa: E402
import cel_cmd30 as C30  # noqa: E402
import cel_cmd31 as C31  # noqa: E402
import cel_cmd32 as C32  # noqa: E402
import cel_cmd33 as C33  # noqa: E402
import cel_cmd34 as C34  # noqa: E402
import cel_cmd35 as C35  # noqa: E402
import cel_cmd36 as C36  # noqa: E402
import cel_cmd37 as C37  # noqa: E402
import cel_cmd38 as C38  # noqa: E402
import cel_cmd39 as C39  # noqa: E402
import cel_cmd40 as C40  # noqa: E402
import cel_cmd41 as C41  # noqa: E402
import cel_cmd42 as C42  # noqa: E402
import cel_cmd43 as C43  # noqa: E402
import cel_cmd44 as C44  # noqa: E402
import cel_cmd45 as C45  # noqa: E402
import cel_cmd46 as C46  # noqa: E402
import cel_cmd47 as C47  # noqa: E402
import cel_cmd48 as C48  # noqa: E402
import cel_cmd49 as C49  # noqa: E402

RUNS = {"krug9": C9.cmd_run9, "krug10": C10.cmd_run10, "krug11": C11.cmd_run11, "krug12": C12.cmd_run12, "krug13": C13.cmd_run13, "krug14": C14.cmd_run14, "krug15": C15.cmd_run15, "krug16": C16.cmd_run16,
        "krug17": C17.cmd_run17, "krug18": C18.cmd_run18, "krug19": C19.cmd_run19, "krug20": C20.cmd_run20, "krug21": C21.cmd_run21, "krug22": C22.cmd_run22, "krug23": C23.cmd_run23, "krug24": C24.cmd_run24,
        "krug25": C25.cmd_run25, "krug26": C26.cmd_run26, "krug27": C27.cmd_run27, "krug28": C28.cmd_run28, "krug29": C29.cmd_run29, "krug30": C30.cmd_run30, "krug31": C31.cmd_run31, "krug32": C32.cmd_run32, "krug33": C33.cmd_run33, "krug34": C34.cmd_run34, "krug35": C35.cmd_run35, "krug36": C36.cmd_run36, "krug37": C37.cmd_run37, "krug38": C38.cmd_run38, "krug39": C39.cmd_run39, "krug40": C40.cmd_run40, "krug41": C41.cmd_run41, "krug42": C42.cmd_run42, "krug43": C43.cmd_run43, "krug44": C44.cmd_run44, "krug45": C45.cmd_run45, "krug46": C46.cmd_run46, "krug47": C47.cmd_run47, "krug48": C48.cmd_run48, "krug49": C49.cmd_run49}
check_late = C49.check_late
doc_late = C49.doc_late
