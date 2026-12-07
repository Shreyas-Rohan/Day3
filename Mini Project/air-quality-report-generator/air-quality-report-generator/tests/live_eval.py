"""LIVE evaluation against the real Groq API (needs GROQ_API_KEY and internet).

Each (city, week) input is tried ONCE with no retries, so the result shows how often the
prompt gets the category right on its own. Run it, change ONE line in a prompt, run it again,
and compare the two pass rates in test-log.md.

Usage:  python tests/live_eval.py [report|precautions]
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ai_tools  # noqa: E402
import aqi_core as core  # noqa: E402

feature = sys.argv[1] if len(sys.argv) > 1 else "report"
key, model = ai_tools.get_api_key(), ai_tools.get_model()
if not key:
    sys.exit("GROQ_API_KEY not found (set it in .env).")

df, _ = core.clean_air_quality(core.read_csv_bytes((ROOT / "data" / "air_quality.csv").read_bytes()))
cities = sorted(df["city"].unique())
weeks = ["2026-10-05", "2026-11-02", "2026-11-09"]       # includes the missing-days and AQI>500 weeks
gen = {"report": ai_tools.generate_weekly_report, "precautions": ai_tools.generate_precautions}[feature]

print(f"Model: {model} | feature: {feature} | prompt file: prompts/"
      f"{'weekly_report' if feature == 'report' else 'precautions'}.txt\n")
print("| # | City | Week | pandas category | Result | Reason |\n|---|---|---|---|---|---|")
passed = total = 0
for city in cities:
    for week in weeks:
        s = core.weekly_summary(df, city, week)
        total += 1
        try:
            gen(s, key, model, max_attempts=1)
            status, why = "PASS", ""
            passed += 1
        except (ai_tools.InvalidAIOutput, ai_tools.AIError) as exc:
            status, why = "FAIL", str(exc).replace("|", "/")[:160]
        print(f"| {total} | {city} | {core.week_label(week)} | {s.category} | {status} | {why} |")
        time.sleep(2)                                      # stay inside free-tier rate limits
print(f"\n**First-attempt pass rate: {passed}/{total}**")
