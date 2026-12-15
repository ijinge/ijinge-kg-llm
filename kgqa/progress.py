"""Low-frequency, flushed progress for redirected Linux worker logs."""

import time

_context = ""


def set_job(arm, seed):
    global _context
    _context = f"{arm}-{seed} "


def report(message):
    print(time.strftime("[%H:%M:%S]"), _context + message, flush=True)


def bar(done, total, width=18):
    filled = min(width, width * done // max(1, total))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


class Progress:
    def __init__(self, phase, total):
        self.phase, self.total = phase, total
        self.start = self.last = time.monotonic()
        report(f"{phase} {bar(0, total)} 0/{total}")

    def update(self, done, detail=""):
        now = time.monotonic()
        if done != self.total and now - self.last <= 2:
            return
        self.last = now
        elapsed = now - self.start
        eta = elapsed * (self.total - done) / done
        report(
            f"{self.phase} {bar(done, self.total)} {done}/{self.total} ({100 * done / self.total:.1f}%) "
            f"{elapsed:.0f}s ETA {eta:.0f}s {detail}".rstrip()
        )
