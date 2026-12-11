from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from claims_qa.claims import Claims, Period, generate


class ClaimsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.claims = Claims(Path(cls.temp.name) / "test.duckdb")
        generate(cls.claims.path, 30_000)

    def test_count_and_flags(self):
        self.assertEqual(self.claims.overview()["rows"], 30_000)
        record = self.claims.review_claim(1007)
        self.assertTrue(record["coding_flag"])
        self.assertTrue(record["missing_summary"])
        self.assertNotEqual(record["recorded_icd"], record["submitted_icd"])
        self.assertIsNone(self.claims.review_claim(30_001))

    def test_readmissions_filter_and_include_previous_period(self):
        discharged = self.claims.review_claim(4)["discharged"]
        admitted = self.claims.review_claim(10004)["admitted"]
        hospital_id = self.claims.review_claim(10004)["hospital_id"]
        self.assertLess(discharged, admitted)
        self.assertEqual((admitted - discharged).days, 15)
        period = Period(start=admitted, end=admitted, hospital_id=hospital_id)
        result = self.claims.readmissions(period)
        self.assertGreater(result["count"], 0)
        self.assertTrue(all(row["hospital_id"] == hospital_id for row in result["rows"]))
        with self.claims.connect() as db:
            self.assertEqual(db.execute(
                "SELECT prior_claim_id FROM admissions WHERE claim_id = 10004"
            ).fetchone()[0], 4)

    def test_date_and_hospital_validation(self):
        with self.assertRaises(ValidationError):
            Period(start=date(2024, 3, 1), end=date(2024, 2, 1))
        with self.assertRaises(ValidationError):
            Period(start=date(2024, 1, 1), end=date(2024, 1, 1), hospital_id=9)
