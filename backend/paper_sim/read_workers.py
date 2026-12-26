"""Share overlapping reads and isolate their execution from background work."""

import asyncio
from concurrent.futures import ThreadPoolExecutor


class ReadWorkers:
    def __init__(self, read, parallelism, name):
        self._read = read
        self._executor = ThreadPoolExecutor(max_workers=parallelism, thread_name_prefix=name)
        self._pending = {}
        self._closing = False
        self.submissions = 0
        self.pending_peak = 0
        self.shared = 0

    async def get(self, *key):
        if self._closing:
            raise RuntimeError("Read workers are shutting down")
        future = self._pending.get(key)
        if future is None:
            future = asyncio.get_running_loop().run_in_executor(self._executor, self._read, *key)
            self._pending[key] = future
            future.add_done_callback(lambda result: self._finished(key, result))
            self.submissions += 1
            self.pending_peak = max(self.pending_peak,len(self._pending))
        else:
            self.shared += 1
        # Closing one tab must not cancel a read shared by another.
        return await asyncio.shield(future)

    def _finished(self, key, future):
        if self._pending.get(key) is future:
            del self._pending[key]
        if not future.cancelled():
            future.exception()

    def snapshot(self):
        return {"pending":len(self._pending),"peak_pending":self.pending_peak,
                "submissions":self.submissions,"shared_reads":self.shared}

    async def close(self):
        self._closing = True
        await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=True)
