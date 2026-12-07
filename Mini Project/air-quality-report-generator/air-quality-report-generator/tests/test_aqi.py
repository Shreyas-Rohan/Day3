"""Offline tests (no API key, no network). Run:  python -m unittest discover -s tests -v"""
import io
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import ai_tools as t  # noqa: E402
import aqi_core as c  # noqa: E402
from fakes import FakeLLM  # noqa: E402

SAMPLE = ROOT / "data" / "air_quality.csv"


def csv_bytes(rows, header="date,city,pm25,pm10,no2,aqi"):
    return (header + "\n" + "\n".join(rows) + "\n").encode()


def load(rows, **kw):
    return c.clean_air_quality(c.read_csv_bytes(csv_bytes(rows, **kw)))[0]


def sample_df():
    return c.clean_air_quality(c.read_csv_bytes(SAMPLE.read_bytes()))[0]


class CategoryAndData(unittest.TestCase):
    def test_01_category_boundaries(self):
        """AQI 0/50/51/100/101/200/201/300/301/400/401/500 map to the official categories."""
        cases = {0: "Good", 50: "Good", 51: "Satisfactory", 100: "Satisfactory", 101: "Moderate",
                 200: "Moderate", 201: "Poor", 300: "Poor", 301: "Very Poor", 400: "Very Poor",
                 401: "Severe", 500: "Severe"}
        for aqi, expected in cases.items():
            self.assertEqual(c.category_of(aqi), expected, aqi)

    def test_02_aqi_above_500(self):
        """Edge case: AQI 512 and 750 are Severe, flagged as beyond the 0-500 scale."""
        df = load(["2026-11-09,Delhi,100,200,50,300", "2026-11-10,Delhi,455,780,96,512",
                   "2026-11-11,Delhi,100,200,50,750"])
        self.assertEqual(c.category_of(512), "Severe")
        self.assertEqual(c.category_of(750), "Severe")
        s = c.weekly_summary(df, "Delhi", "2026-11-09")
        self.assertTrue(s.beyond_scale)
        self.assertEqual(s.worst_day["aqi"], 750)

    def test_03_weekly_average_and_rounding(self):
        """Weekly average is rounded half-up before categorising (100.5 -> 101 -> Moderate)."""
        df = load(["2026-10-05,A,1,1,1,100", "2026-10-06,A,1,1,1,101"])
        s = c.weekly_summary(df, "A", "2026-10-05")
        self.assertEqual(s.avg_aqi, 101)
        self.assertEqual(s.category, "Moderate")

    def test_04_stats_match_hand_calculation(self):
        """Averages, worst day and best day equal hand-computed values."""
        df = load(["2026-10-05,A,10,20,30,40", "2026-10-06,A,20,40,50,80",
                   "2026-10-07,A,30,60,70,120", "2026-10-08,B,99,99,99,400"])
        s = c.weekly_summary(df, "A", "2026-10-05")
        self.assertEqual((s.avg_aqi, s.category), (80, "Satisfactory"))
        self.assertEqual((s.avg_pm25, s.avg_pm10, s.avg_no2), (20.0, 40.0, 50.0))
        self.assertEqual((s.worst_day["aqi"], s.worst_day["date"]), (120, pd.Timestamp("2026-10-07")))
        self.assertEqual((s.best_day["aqi"], s.best_day["date"]), (40, pd.Timestamp("2026-10-05")))
        self.assertEqual(s.days_with_data, 3)          # city B's row is excluded by the filter

    def test_05_week_with_missing_days(self):
        """Edge case: a week with missing days reports days_with_data and the missing dates."""
        df = sample_df()
        s = c.weekly_summary(df, "Chennai", "2026-11-02")
        self.assertEqual(s.days_with_data, 4)
        self.assertEqual([d.strftime("%Y-%m-%d") for d in s.missing_dates],
                         ["2026-11-04", "2026-11-05", "2026-11-06"])
        self.assertIn("days_missing", s.to_prompt_facts())
        self.assertEqual(len(s.to_prompt_facts()["days_missing"]), 3)

    def test_06_missing_columns_error(self):
        """A wrong file (missing columns) raises a clear error naming the missing columns."""
        with self.assertRaises(c.DataError) as cm:
            c.clean_air_quality(c.read_csv_bytes(b"day,town,value\n2026-01-01,X,5\n"))
        self.assertIn("Missing required column", str(cm.exception))
        self.assertIn("aqi", str(cm.exception))

    def test_07_empty_file_errors(self):
        """Empty bytes, header-only file and whitespace-only file all give clear errors."""
        for data in (b"", b"   \n", b"date,city,pm25,pm10,no2,aqi\n"):
            with self.assertRaises(c.DataError):
                c.clean_air_quality(c.read_csv_bytes(data))

    def test_08_invalid_rows_ignored(self):
        """Bad dates, missing AQI and negative AQI rows are dropped with a note."""
        rows = ["2026-10-05,A,1,1,1,50", "not-a-date,A,1,1,1,60", "2026-10-07,A,1,1,1,",
                "2026-10-08,A,1,1,1,-5", "2026-10-09,,1,1,1,70"]
        df, notes = c.clean_air_quality(c.read_csv_bytes(csv_bytes(rows)))
        self.assertEqual(len(df), 1)
        self.assertTrue(any("4 of 5" in n for n in notes))

    def test_09_duplicates_and_header_case(self):
        """Duplicate city/date rows are averaged; header case/spacing is tolerated."""
        raw = csv_bytes(["2026-10-05,A,1,1,1,50", "2026-10-05,A,1,1,1,70"],
                        header=" Date,CITY,PM25,pm10,No2,AQI")
        df, notes = c.clean_air_quality(c.read_csv_bytes(raw))
        self.assertEqual((len(df), int(df.aqi[0])), (1, 60))
        self.assertTrue(any("duplicate" in n for n in notes))

    def test_10_sample_csv_is_valid(self):
        """The bundled sample has >=180 rows, all 6 columns and the two edge-case weeks."""
        df = sample_df()
        self.assertGreaterEqual(len(df), 180)
        self.assertTrue(set(c.REQUIRED_COLUMNS) <= set(df.columns))
        self.assertGreater(df.aqi.max(), 500)
        self.assertTrue(set(df.category.unique()) <= set(c.CATEGORIES))
        # pandas category on every row equals the boundary table
        self.assertTrue(all(c.category_of(a) == k for a, k in zip(df.aqi, df.category)))

    def test_11_report_text_has_source_and_dates(self):
        """Download text states data source and date range and the pandas figures."""
        df = sample_df()
        s = c.weekly_summary(df, "Mumbai", "2026-10-05")
        txt = c.build_report_text(s, "Synthetic sample", c.dataset_range(df), report="Body.",
                                  precautions=["a", "b", "c"], model="m")
        for needle in ("Data source: Synthetic sample", "5 October 2026 to 6 December 2026",
                       f"Weekly average AQI: {s.avg_aqi} ({s.category})", "not medical advice"):
            self.assertIn(needle, txt)


class AIRule(unittest.TestCase):
    def setUp(self):
        df = sample_df()
        self.delhi = c.weekly_summary(df, "Delhi", "2026-11-09")        # Very Poor, worst day Severe
        self.mumbai = c.weekly_summary(df, "Mumbai", "2026-11-09")

    def test_12_good_report_accepted(self):
        """A correct report (right category, ~150 words) passes on the first attempt."""
        r = t.generate_weekly_report(self.delhi, "k", "m", call=FakeLLM("good"))
        self.assertEqual(r.attempts, 1)
        self.assertEqual(r.data["aqi_category"], self.delhi.category)
        self.assertTrue(120 <= t.word_count(r.data["report"]) <= 180)

    def test_13_wrong_category_rejected_then_retried(self):
        """CRITICAL RULE: a wrong category is rejected; the retry is accepted."""
        llm = FakeLLM("wrong_first")
        r = t.generate_weekly_report(self.delhi, "k", "m", call=llm)
        self.assertEqual((r.attempts, llm.calls), (2, 2))

    def test_14_always_wrong_category_never_shown(self):
        """If the AI keeps writing the wrong category, nothing is returned (error instead)."""
        llm = FakeLLM("always_wrong")
        with self.assertRaises(t.InvalidAIOutput):
            t.generate_weekly_report(self.delhi, "k", "m", call=llm)
        self.assertEqual(llm.calls, t.MAX_ATTEMPTS)

    def test_15_category_in_text_must_match_even_if_field_is_right(self):
        """The category field says Very Poor but the text says Good -> rejected."""
        data = {"aqi_category": self.delhi.category,
                "report": "The air was Good this week. " + "word " * 140}
        problems, _ = t.validate_report(data, self.delhi)
        self.assertTrue(any("Good" in p for p in problems))

    def test_16_report_word_limit(self):
        """A report far from 150 words is rejected."""
        with self.assertRaises(t.InvalidAIOutput):
            t.generate_weekly_report(self.delhi, "k", "m", call=FakeLLM("long_report"))

    def test_17_invalid_json_handled(self):
        """Non-JSON AI output is rejected with a message, not a crash."""
        with self.assertRaises(t.InvalidAIOutput) as cm:
            t.generate_weekly_report(self.delhi, "k", "m", call=FakeLLM("bad_json"))
        self.assertIn("JSON", str(cm.exception))

    def test_18_precautions_exactly_three_and_category(self):
        """Precautions: exactly 3 tips; wrong category rejected."""
        r = t.generate_precautions(self.delhi, "k", "m", call=FakeLLM("good"))
        self.assertEqual(len(r.data["precautions"]), 3)
        with self.assertRaises(t.InvalidAIOutput):
            t.generate_precautions(self.delhi, "k", "m", call=FakeLLM("two_tips"))
        with self.assertRaises(t.InvalidAIOutput):
            t.generate_precautions(self.delhi, "k", "m", call=FakeLLM("always_wrong"))

    def test_19_precautions_reject_medical_wording(self):
        """Responsible AI: precautions with doses/medicine/treatment wording are rejected."""
        with self.assertRaises(t.InvalidAIOutput) as cm:
            t.generate_precautions(self.delhi, "k", "m", call=FakeLLM("medical"))
        self.assertIn("medical", str(cm.exception))

    def test_20_comparison_one_paragraph_both_categories(self):
        """Comparison: one paragraph naming both cities and both computed categories."""
        r = t.generate_comparison(self.delhi, self.mumbai, "k", "m", call=FakeLLM("good"))
        text = r.data["comparison"]
        self.assertNotIn("\n", text)
        for s in (self.delhi, self.mumbai):
            self.assertIn(s.city, text)
            self.assertIn(s.category, text)
        with self.assertRaises(t.InvalidAIOutput):
            t.generate_comparison(self.delhi, self.mumbai, "k", "m", call=FakeLLM("always_wrong"))

    def test_21_invented_number_triggers_warning(self):
        """A number that is not in the computed facts produces a visible warning."""
        data = {"aqi_category": self.delhi.category,
                "report": f"{self.delhi.category} week. " + "word " * 140 + "AQI 999"}
        _, warnings = t.validate_report(data, self.delhi)
        self.assertTrue(any("999" in w for w in warnings))

    def test_22_prompt_sends_only_summary_not_csv(self):
        """Privacy/size rule: the prompt holds a small facts object, never the CSV rows."""
        seen = []

        def spy(messages, api_key, model):
            seen.append(messages[1]["content"])
            return FakeLLM("good")(messages, api_key, model)

        t.generate_weekly_report(self.delhi, "k", "m", call=spy)
        self.assertLess(len(seen[0]), 1500)
        self.assertNotIn("2026-10-05", seen[0])            # no raw dates/rows from the CSV
        self.assertNotIn("pm10,no2", seen[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
