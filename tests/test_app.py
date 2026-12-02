import pathlib
from streamlit.testing.v1 import AppTest
APP = str(pathlib.Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

def test_app_runs_and_scores_synthetic():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Synthetic (smoke test only)").run()
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception
    assert len(at.metric) == 5 and len(at.dataframe) >= 1
