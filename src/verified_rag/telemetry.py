import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

SERVICE_NAME = "verified-rag"
ENDPOINT_VAR = "OTEL_EXPORTER_OTLP_ENDPOINT"
CONSOLE_VAR = "VERIFIED_RAG_TRACE_CONSOLE"


def get_tracer():
    return trace.get_tracer(SERVICE_NAME)


def build_provider(environ=None):
    if environ is None:
        environ = os.environ
    endpoint = environ.get(ENDPOINT_VAR, "")
    console = environ.get(CONSOLE_VAR, "") == "1"
    if endpoint == "" and not console:
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    if endpoint != "":
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if console:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    return provider


def setup_telemetry(environ=None):
    provider = build_provider(environ)
    if provider is not None:
        trace.set_tracer_provider(provider)
    return provider
