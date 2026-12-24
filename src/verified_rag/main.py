from verified_rag.api import create_app
from verified_rag.telemetry import setup_telemetry

setup_telemetry()
app = create_app()
