"""Exercise the native-call process boundary without opening a terminal."""
from datetime import datetime, timezone

import pytest

from xauusd.feed import MT5WorkerFeed


class Connection:
    def __init__(self, *, ready=True, payload=None, receive_error=None):
        self.ready = ready
        self.payload = payload or {"status": "CONNECTED", "quote": {"mid": 4000.1}}
        self.receive_error = receive_error
        self.sent = []
        self.closed = False
        self.waited = []

    def send(self, value):
        self.sent.append(value)

    def poll(self, timeout):
        self.waited.append(timeout)
        return self.ready

    def recv(self):
        if self.receive_error:
            raise self.receive_error
        return self.payload

    def close(self):
        self.closed = True


class Process:
    def __init__(self, *args, **kwargs):
        self.alive = False
        self.started = False
        self.terminated = False
        self.closed = False
        self.joined = []
        self.kwargs = kwargs

    def start(self):
        self.alive = True
        self.started = True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False

    def join(self, timeout):
        self.joined.append(timeout)

    def close(self):
        self.closed = True


class Context:
    def __init__(self, connection):
        self.parent = connection
        self.child = Connection()
        self.process = None

    def Pipe(self):
        return self.parent, self.child

    def Process(self, *args, **kwargs):
        self.process = Process(*args, **kwargs)
        return self.process


def test_successful_worker_stays_alive_and_reuses_pipe(monkeypatch):
    import multiprocessing
    context = Context(Connection())
    monkeypatch.setattr(multiprocessing, "get_context", lambda mode: context)
    feed = MT5WorkerFeed({"mt5_timeout_seconds": 3})
    now = datetime(2026, 11, 16, tzinfo=timezone.utc)
    assert feed.poll(now)["status"] == "CONNECTED"
    assert feed.poll(now)["status"] == "CONNECTED"
    assert context.process.started and context.process.kwargs["daemon"]
    assert context.child.closed
    assert context.parent.sent == [("poll", now), ("poll", now)]
    assert context.parent.waited == [3., 3.]
    feed.close()
    assert context.parent.sent[-1] == ("close", None)
    assert context.process.closed and context.parent.closed


def test_native_timeout_terminates_owned_worker_and_next_poll_restarts(monkeypatch):
    import multiprocessing
    contexts = [Context(Connection(ready=False)), Context(Connection())]
    created = []

    def next_context(mode):
        assert mode == "spawn"
        result = contexts[len(created)]
        created.append(result)
        return result

    monkeypatch.setattr(multiprocessing, "get_context", next_context)
    feed = MT5WorkerFeed({"mt5_timeout_seconds": .1, "mt5_symbol": "XAUUSD.demo"})
    now = datetime(2026, 11, 16, tzinfo=timezone.utc)
    result = feed.poll(now)
    assert result["status"] == "DISCONNECTED"
    assert result["symbol"] == "XAUUSD.demo" and result["quote"] is None
    assert "did not respond" in result["reason"]
    assert contexts[0].process.terminated and contexts[0].process.closed
    assert contexts[0].parent.closed
    assert feed.connection is None and feed.process is None
    assert feed.poll(now)["status"] == "CONNECTED"
    assert len(created) == 2
    feed.close()


@pytest.mark.parametrize("error", [EOFError("worker exited"), BrokenPipeError("broken channel")])
def test_broken_worker_channel_returns_unavailable_and_cleans_up(monkeypatch, error):
    import multiprocessing
    context = Context(Connection(receive_error=error))
    monkeypatch.setattr(multiprocessing, "get_context", lambda mode: context)
    feed = MT5WorkerFeed({})
    result = feed.poll(datetime(2026, 11, 16, tzinfo=timezone.utc))
    assert result["status"] == "DISCONNECTED"
    assert context.process.terminated and context.process.closed
    assert context.parent.closed
    assert feed.process is None and feed.connection is None
