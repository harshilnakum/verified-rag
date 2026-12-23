import time


class TraceRecorder:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.steps = []

    def add(self, name, **data):
        entry = {"step": name, "ms": self.elapsed_ms()}
        entry.update(data)
        self.steps.append(entry)

    def elapsed_ms(self):
        return int((self.clock() - self.started) * 1000)
