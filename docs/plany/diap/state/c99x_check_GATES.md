# C99x independent check

G1 CHECK: python3 docs/plany/diap/krugi/c99x_independent.py
EXPECT: independent daily accounting and all eight metrics agree within 1e-10; max date <=2021-12-30.
EVIDENCE: exit 0; PASS; max date 2021-12-30 18:40:00; max metric delta 8.881784197001252e-16.

G2 CHECK: inspect source of base execution and transformations.
EXPECT: positions originate from next-bar engine; seasonal removal uses entry date; delay is positional sensitivity only.
EVIDENCE: inspected c_dannye.chitat_bary/chitat_imoex (parquet date filters before conversion); c_ispolnenie._ispolnit executes previous plan; source C99x transforms whole positive series by entry date and shifts positions. No candidate certification: signals shared with author.

G3 CHECK: independent synthetic tests in above command.
EXPECT: season boundaries, delay, fees and dividends correct.
EVIDENCE: synthetic() passed before loading market; entry on May14 held across May15 retained; entry Aug15 removed; delayed removed signals remain zero; log(1.1)+0.87*0.01-2*0.001 checked to1e-12.
