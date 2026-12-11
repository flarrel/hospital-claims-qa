from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from pydantic import BaseModel, ConfigDict, Field, model_validator


DEFAULT_ROWS = 520_000
FIRST_DAY = date(2020, 1, 1)

GENERATE = """
CREATE TABLE claims AS
WITH ids AS (
    SELECT
        i AS claim_id,
        ((i - 1) % 10000) + 1 AS member_id,
        (i - 1) // 10000 AS visit,
        i % 8 + 1 AS hospital_id,
        i % 11 > 2 AS inpatient,
        (i + (i - 1) // 10000) % 19 = 0 AS missing_summary,
        (i + (i - 1) // 10000) % 53 = 0 AS coding_flag,
        (i + (i - 1) // 10000) % 4 + 1 AS group_number
    FROM range(1, $1 + 1) AS seq(i)
), visits AS (
    SELECT *,
        DATE '2020-01-01' + CAST(
            visit * (17 + (member_id % 3) * 11) - (visit % 2) * 8 + member_id % 66
            AS INTEGER
        ) AS admitted
    FROM ids
)
SELECT claim_id, member_id, hospital_id, inpatient, admitted,
    admitted + CAST(CASE WHEN inpatient THEN 1 + claim_id % 5 ELSE 0 END AS INTEGER)
        AS discharged,
    missing_summary, coding_flag,
    'SIM-G0' || group_number AS claim_group,
    (['A09', 'I10', 'J18.9', 'N39.0'])[group_number] AS recorded_icd,
    (['A09', 'I10', 'J18.9', 'N39.0'])[
        CASE WHEN coding_flag THEN group_number % 4 + 1 ELSE group_number END
    ] AS submitted_icd
FROM visits
ORDER BY admitted, claim_id
"""

READMISSIONS = """
CREATE TABLE admissions AS
SELECT claim_id, member_id, hospital_id, admitted, discharged,
       lag(claim_id) OVER history AS prior_claim_id,
       lag(discharged) OVER history AS prior_discharge
FROM claims
WHERE inpatient
WINDOW history AS (PARTITION BY member_id ORDER BY admitted, claim_id)
"""


class Period(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: date
    end: date
    hospital_id: int | None = Field(default=None, ge=1, le=8)

    @model_validator(mode="after")
    def ordered(self):
        if self.start > self.end:
            raise ValueError("Tanggal mulai harus sebelum atau sama dengan tanggal akhir.")
        return self

    def parameters(self):
        return [self.start, self.end, self.hospital_id, self.hospital_id]


def generate(path: Path, rows: int = DEFAULT_ROWS):
    if rows < 1:
        raise ValueError("Claim count must be positive.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete database only after both tables have been created.
    with TemporaryDirectory(prefix="generate-", dir=path.parent) as temp:
        pending = Path(temp) / path.name
        with duckdb.connect(str(pending), config={"threads": "2"}) as db:
            db.execute(GENERATE, [rows])
            db.execute("CREATE UNIQUE INDEX claim_ids ON claims (claim_id)")
            db.execute(READMISSIONS)
            db.execute("CHECKPOINT")
        pending.replace(path)


class Claims:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        with duckdb.connect(str(self.path), read_only=True, config={"threads": "2"}) as db:
            yield db

    def overview(self):
        with self.connect() as db:
            rows, start, end, reviewers = db.execute(
                "SELECT count(*), min(admitted), max(admitted), "
                "count(*) FILTER (WHERE coding_flag OR missing_summary) FROM claims"
            ).fetchone()
        return {"rows": rows, "start": start, "as_of": end, "review_flags": reviewers}

    def readmissions(self, period: Period):
        filters = (
            "admitted BETWEEN ? AND ? AND (? IS NULL OR hospital_id = ?) "
            "AND date_diff('day', prior_discharge, admitted) BETWEEN 1 AND 30"
        )
        with self.connect() as db:
            args = period.parameters()
            count = db.execute(f"SELECT count(*) FROM admissions WHERE {filters}", args).fetchone()[0]
            rows = db.execute(
                "SELECT claim_id, hospital_id, admitted, prior_claim_id, prior_discharge, "
                f"date_diff('day', prior_discharge, admitted) AS days FROM admissions WHERE {filters} "
                "ORDER BY admitted DESC, claim_id LIMIT 12",
                args,
            )
            return {"count": count, "rows": records(rows)}

    def coding_review(self, period: Period):
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT claim_group, count(*) AS claims,
                       count(*) FILTER (WHERE coding_flag) AS flagged
                FROM claims
                WHERE admitted BETWEEN ? AND ? AND (? IS NULL OR hospital_id = ?)
                GROUP BY claim_group ORDER BY flagged DESC, claim_group
                """,
                period.parameters(),
            )
            result = records(rows)
        return {"count": sum(row["flagged"] for row in result), "rows": result}

    def missing_summaries(self, period: Period):
        filters = "admitted BETWEEN ? AND ? AND (? IS NULL OR hospital_id = ?) AND missing_summary"
        with self.connect() as db:
            args = period.parameters()
            count = db.execute(f"SELECT count(*) FROM claims WHERE {filters}", args).fetchone()[0]
            rows = db.execute(
                f"SELECT claim_id, hospital_id, admitted FROM claims WHERE {filters} "
                "ORDER BY admitted DESC, claim_id LIMIT 12",
                args,
            )
            return {"count": count, "rows": records(rows)}

    def review_claim(self, claim_id: int):
        with self.connect() as db:
            result = records(db.execute(
                """
                SELECT claim_id, hospital_id, admitted, discharged, claim_group,
                       recorded_icd, submitted_icd, missing_summary, coding_flag
                FROM claims WHERE claim_id = ?
                """,
                [claim_id],
            ))
        return result[0] if result else None


def records(cursor):
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, values, strict=True)) for values in cursor.fetchall()]
