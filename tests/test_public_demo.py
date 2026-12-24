"""Exercise the deployed entry point; public users never supply student records."""
import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("model_type", ["Linear Regression", "Polynomial Regression (Degree 2)"])
def test_public_demo(model_type):
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "public_demo.py", default_timeout=45
    ).run()
    assert not app.exception
    assert not app.radio
    assert not app.get("file_uploader")
    assert any("synthetic data only" in info.value for info in app.info)
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["dataset_label"] == "Synthetic demonstration"
    assert len(app.session_state["df"]) == 254
    app.sidebar.selectbox[0].set_value("📊 Data Overview").run()
    assert not app.exception and app.dataframe
    app.sidebar.selectbox[0].set_value("📈 EDA").run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("🤖 Model Training").run()
    model_selector = next(x for x in app.selectbox if x.label == "Select model type:")
    model_selector.set_value(model_type).run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 4 and app.session_state["model_type"] == model_type
    app.sidebar.selectbox[0].set_value("🔮 Predictions").run()
    assert not app.exception
    assert not app.number_input
    selector = next(x for x in app.selectbox if x.label == "Select a fictional sample for prediction")
    selector.set_value(5).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Predicted FinalExam" in item.value for item in app.markdown)
    app.sidebar.selectbox[0].set_value("📥 Download Results").run()
    assert not app.exception
    assert len(app.get("download_button")) == 3
    app.sidebar.selectbox[0].set_value("🏠 Home").run()
    app.button[0].click().run()
    assert not app.exception
    assert "model" not in app.session_state


def test_local_entrypoint_keeps_upload_choice():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not app.exception
    assert "📁 Upload your own Excel file" in app.radio[0].options
    assert app.get("file_uploader")
