"""Resident native packages, independent request caches and one CUDA stream.

Construct every backend serially, before any worker starts: native session
construction temporarily patches shared forwards. No profiling in clean timing.
"""
import time

from .native_block_session import NativeBlockSession

XP, DS = 'xpress_r4', 'dspark_b7'


class NativeRequestBackend:
    def __init__(self, torch, packages, ids, cap=128, *, stream=None):
        self.torch = torch
        self.session = NativeBlockSession(torch, packages, XP, ids, cap=cap)
        other = NativeBlockSession(torch, packages, DS, ids, cap=cap)
        self.session.install_template(other)
        # A resident worker processes one request at a time. Reusing its warmed
        # stream avoids accumulating one cuBLAS workspace per new stream.
        self.stream = torch.cuda.Stream() if stream is None else stream
        self.initial_ids = self.session.known_ids()
        self.initial_useful = len(self.initial_ids)-ids.shape[1]

    @property
    def done(self):
        return self.session.done

    def block(self, mode):
        torch = self.torch
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            at = time.perf_counter()
            before = self.session.start
            progress = self.session.step(mode)
            self.stream.synchronize()
            elapsed = time.perf_counter()-at
            return dict(progress=progress, service_seconds=elapsed,
                context=before, terminal=self.done,
                native_progress=self.session.last_native_progress,
                context_after=self.session.start,
                visible_tokens=self.session._known_end,
                cap_end=int(self.session.state['max_length']))

    def output(self):
        with self.torch.inference_mode():
            return self.session.known_ids()
