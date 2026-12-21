# SPDX-License-Identifier: MIT
"""The synthetic shift-work wellbeing survey and its codebook (invented), shared by test_semantics_codebooks.py and
tests/api/test_upload_semantics.py."""

from __future__ import annotations

import polars as pl

N = 240

CODEBOOK = """Shift-work wellbeing survey 2031 codebook. Weights must be applied to produce population estimates.

Variable Name: RESPNO
SAS Label: Respondent sequence number
English Text: Respondent sequence number.

Variable Name: SHIFTHR
SAS Label: Hours of night shift last week
Code or Value\tValue Description\tCount\tCumulative
0 to 64\tRange of Values\t200\t200
65\t65 hours or more\t20\t220
777\tRefused\t10\t230
999\tDon't know\t10\t240
.\tMissing\t0\t240

Variable Name: SLEEPOK
SAS Label: Sleeps well most nights
| Code or Value | Value Description | Count | Cumulative |
|---|---|---|---|
| 1 | Yes | 120 | 120 |
| 2 | No | 100 | 220 |
| 7 | Refused | 10 | 230 |
| 9 | Don't know | 10 | 240 |
"""


def _survey() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "RESPNO": list(range(50001, 50001 + N)),
            "SHIFTHR": [65 if i < 20 else 777 if i < 30 else 999 if i < 40 else i % 60 for i in range(N)],
            "SLEEPOK": [7 if i < 10 else 9 if i < 20 else 1 + i % 2 for i in range(N)],
            "sleep_dur": [3 + i % 9 for i in range(N)],
            "sleep_dur_unit": ["months" if i % 2 else "years" for i in range(N)],
        }
    )
