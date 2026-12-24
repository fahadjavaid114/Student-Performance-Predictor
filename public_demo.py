"""Streamlit Community Cloud entry point with synthetic-only data and predictions."""
from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).with_name("app.py")),
    init_globals={"PUBLIC_DEMO": True},
)
