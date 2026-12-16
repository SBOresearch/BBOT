"""Shared checkpoint and progress routines."""
from contextlib import contextmanager
import csv
from io import StringIO
import json
import os
import signal

# Limit numerical libraries before importing NumPy, SciPy, or Torch.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

from run_io import save_text
import traffic_search as search

SEEDS = tuple(range(2026112001, 2026112021))
SMOKE_SEEDS = (2026112099,)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_csv(path, fields, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, stream.getvalue())


@contextmanager
def output_lock(path):
    with path.open("a+b") as handle:
        if not path.stat().st_size:
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another launcher is running in this output directory") from exc
        yield


def init_worker(stop):
    search.STOP = stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)
