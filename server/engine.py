"""Run a scheduler on its own thread, so slow model steps never block the HTTP layer."""

import logging
import queue
import threading

from core.request import Request
from core.scheduler import Scheduler

log = logging.getLogger(__name__)


class Engine:
    """The only thing HTTP code talks to. Requests go in here and tokens come out of `emit`."""

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.inbox: queue.SimpleQueue[Request | None] = queue.SimpleQueue()
        self.failed = False
        self.thread = threading.Thread(target=self.run, name="engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.inbox.put(None)
        self.thread.join()

    def check(self, request: Request) -> None:
        """Raise ValueError if this request could never run."""
        self.scheduler.check(request)

    def submit(self, request: Request) -> None:
        self.inbox.put(request)
        if self.failed:  # checked after the put, so a request can't slip in as the engine dies
            self.drain()

    def run(self) -> None:
        busy = False
        try:
            while True:
                # Wait only when there is nothing to work on.
                while not busy or not self.inbox.empty():
                    request = self.inbox.get()
                    if request is None:
                        self.scheduler.fail_all()
                        return
                    try:
                        self.scheduler.submit(request)
                    except ValueError:
                        log.exception("refused a request that should have been checked earlier")
                        request.finish("error")
                        continue
                    busy = True
                busy = self.scheduler.step()
        except Exception:
            # After a failed step the cache can't be trusted, so stop and say so.
            log.exception("the engine stopped")
            self.failed = True
            self.scheduler.fail_all()
            self.drain()

    def drain(self) -> None:
        """Fail requests that arrived too late for the engine to see."""
        while True:
            try:
                request = self.inbox.get_nowait()
            except queue.Empty:
                return
            if request:
                request.finish("error")
