"""Smoke test: runs app.py top-to-bottom against a MOCKED Streamlit and a fake LLM.

It proves the UI code path (load -> validate -> stats -> chart -> AI -> download text) has no
crashes. It does NOT render real widgets; do a manual run with `streamlit run app.py` too.
"""
import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from fakes import FakeLLM  # noqa: E402


def make_streamlit(city_idx=0, other_idx=0, week_idx=-1, button=True, uploaded=None):
    st = MagicMock(name="streamlit")
    st.cache_data = lambda *a, **k: (lambda f: f)
    st.columns.side_effect = lambda n: [st] * (n if isinstance(n, int) else len(n))  # columns act like st
    st.file_uploader.return_value = uploaded

    def selectbox(label, options, index=0, format_func=None, **k):
        options = list(options)
        if label == "City":
            return options[city_idx]
        if label.startswith("Compare"):
            return options[other_idx]
        return options[index]
    st.selectbox.side_effect = selectbox
    st.button.return_value = button
    st.session_state = {}
    st.secrets.get.return_value = None
    st.stop.side_effect = SystemExit
    return st


class AppSmoke(unittest.TestCase):
    def run_app(self, st):
        import ai_tools
        llm = FakeLLM("wrong_first")                 # also exercises reject + retry inside the UI path
        patches = [mock.patch.dict(sys.modules, {"streamlit": st}),
                   mock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-key-for-test"})]
        for name in ("generate_weekly_report", "generate_precautions", "generate_comparison"):
            orig = getattr(ai_tools, name)
            patches.append(mock.patch.object(
                ai_tools, name, side_effect=lambda *a, _o=orig, **k: _o(*a, call=llm, **k)))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        sys.modules.pop("app", None)
        importlib.import_module("app")
        sys.modules.pop("app", None)
        return llm

    def test_app_runs_end_to_end_on_sample_csv(self):
        """App runs on the bundled sample with a comparison city and produces a download."""
        st = make_streamlit(city_idx=1, other_idx=1)      # Chennai vs next city
        self.run_app(st)
        st.error.assert_not_called()
        st.download_button.assert_called_once()
        text = st.download_button.call_args.kwargs["data"]
        self.assertIn("WEEKLY AIR QUALITY REPORT", text)
        self.assertIn("CITY COMPARISON", text)
        self.assertIn("Data source: Synthetic sample dataset", text)

    def test_app_shows_error_for_wrong_file(self):
        """An uploaded CSV with wrong columns shows st.error and stops (no crash)."""
        up = MagicMock()
        up.name, up.getvalue.return_value = "bad.csv", b"a,b\n1,2\n"
        st = make_streamlit(uploaded=up)
        with self.assertRaises(SystemExit):
            self.run_app(st)
        self.assertIn("Missing required column", st.error.call_args.args[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
