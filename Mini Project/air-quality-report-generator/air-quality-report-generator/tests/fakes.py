"""A fake LLM for offline tests. Same call signature as ai_tools.call_groq(messages, api_key, model)."""
import json

CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def other(cat):
    return CATEGORIES[(CATEGORIES.index(cat) + 2) % 6]


class FakeLLM:
    """mode: good | wrong_first | always_wrong | bad_json | medical | two_tips | long_report"""

    def __init__(self, mode="good"):
        self.mode, self.calls = mode, 0

    def __call__(self, messages, api_key, model):
        self.calls += 1
        if self.mode == "bad_json":
            return "Sorry, here is your report: not json"
        facts = json.loads(messages[1]["content"].split("FACTS:\n", 1)[1])
        system = messages[0]["content"]
        wrong = self.mode == "always_wrong" or (self.mode == "wrong_first" and self.calls == 1)
        if "weekly air-quality report" in system:
            cat = facts["weekly_aqi_category"]
            shown = other(cat) if wrong else cat
            w, b = facts["worst_day"], facts["best_day"]
            text = (f"This week in {facts['city']}, air quality was {shown}, with a weekly average "
                    f"AQI of {facts['weekly_average_aqi']}. The worst day was {w['date']} with an AQI "
                    f"of {w['aqi']}, which falls in the {w['category']} range. The best day was "
                    f"{b['date']} with an AQI of {b['aqi']}, which falls in the {b['category']} range. "
                    "Average particle levels stayed close to the figures shown on the dashboard, so "
                    "residents can use the chart to plan their week. Please check local updates each "
                    "morning, because conditions can change quickly from one day to the next. Plan "
                    "outdoor activity for the cleaner hours of the day, keep children and older family "
                    "members in mind, and share this report with neighbours who may not have seen it "
                    "yet. Remember that these readings describe the whole city on average, so "
                    "conditions near busy roads may feel different.")
            if self.mode == "long_report":
                text = text.split(". Average")[0] + "."
            return json.dumps({"aqi_category": shown, "report": text})
        if "health-safe tips" in system:
            cat = facts["aqi_category"]
            shown = other(cat) if wrong else cat
            tips = ["Plan outdoor exercise for the hours when traffic is lightest.",
                    "Keep windows closed during busy traffic hours and ventilate when air improves.",
                    "Check the daily air quality update before planning long outdoor activity."]
            if self.mode == "medical":
                tips[2] = "Take a prescribed dose of medicine before going outside."
            if self.mode == "two_tips":
                tips = tips[:2]
            return json.dumps({"aqi_category": shown, "precautions": tips})
        if "Compare the air quality" in system:
            a, b = facts["cities"]
            ca = other(a["weekly_aqi_category"]) if wrong else a["weekly_aqi_category"]
            text = (f"{a['city']} had {ca} air this week with a weekly average AQI of "
                    f"{a['weekly_average_aqi']}, while {b['city']} had {b['weekly_aqi_category']} air "
                    f"with a weekly average AQI of {b['weekly_average_aqi']}. Residents of the city "
                    "with the lower figure breathed cleaner air on average, although daily readings "
                    "moved up and down, so it is worth checking each day before planning outdoor "
                    "activities.")
            return json.dumps({"comparison": text})
        raise AssertionError("unknown prompt")
