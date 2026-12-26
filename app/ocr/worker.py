"""Run inference in one disposable Windows worker to release native runtime caches."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from app.ocr.pipeline import Pipeline, Trace

_pipeline = None


def _initialize(settings, paths):
    global _pipeline
    _pipeline = Pipeline(settings, paths)
    return _pipeline.device


def _process(payload, diagnostics):
    result, counts = run_request(_pipeline, payload, diagnostics)
    return result, counts, _pipeline.device


class DesktopWorker:
    """The API queue serializes access. Only data from the validated request crosses the pipe."""

    def __init__(self, settings, paths):
        self.pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        try:
            self.device = self.pool.submit(_initialize, settings, paths).result()
        except Exception:
            self.close()
            raise

    def run(self, payload, diagnostics):
        result, counts, self.device = self.pool.submit(_process, payload, diagnostics).result()
        return result, counts

    def close(self):
        self.pool.shutdown(wait=False)


def run_request(pipeline, payload, diagnostics):
    if isinstance(pipeline, DesktopWorker):
        return pipeline.run(payload, diagnostics)
    if not diagnostics:
        return pipeline.run(payload), None
    # Only return counts, never trace, source pixels or recognized text in headers.
    trace = Trace()
    result = pipeline.run(payload, trace)
    counts = (
        f"detected={len(trace.raw)},groups={trace.groups},"
        f"recognized={trace.recognized},sfx={trace.skipped_sfx}"
    )
    return result, counts
