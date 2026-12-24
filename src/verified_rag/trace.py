import time

from verified_rag.telemetry import get_tracer


class TraceRecorder:
    def __init__(self, clock=time.monotonic, tracer=None):
        self.clock = clock
        self.started = clock()
        self.steps = []
        self.tracer = tracer
        if self.tracer is None:
            self.tracer = get_tracer()

    def add(self, name, **data):
        entry = {"step": name, "ms": self.elapsed_ms()}
        entry.update(data)
        self.steps.append(entry)

    def elapsed_ms(self):
        return int((self.clock() - self.started) * 1000)

    def span(self, name):
        return self.tracer.start_as_current_span(name)
