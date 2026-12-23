"""Exercise the actual Streamlit navigation using synthetic data only."""
from streamlit.testing.v1 import AppTest
from pathlib import Path

def test_synthetic_workflow():
    app=AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=30).run()
    assert not app.exception
    app.radio[0].set_value("🎯 Use sample data for demonstration").run()
    app.button[0].click().run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("📊 Data Overview").run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("🤖 Model Training").run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric)==4
    app.sidebar.selectbox[0].set_value("🔮 Predictions").run()
    app.button[0].click().run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("📥 Download Results").run()
    assert not app.exception
