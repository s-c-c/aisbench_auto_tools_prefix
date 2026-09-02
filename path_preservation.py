import errno
import glob
import logging
import os
import signal
import threading
from contextlib import contextmanager


class _ExclusiveFileLock:
    def __init__(self, path):
        self.path = path
        self.fd = None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(self.fd).st_size == 0:
                    os.write(self.fd, b"\0")
                    os.fsync(self.fd)
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(self.fd)
            self.fd = None
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise RuntimeError(
                    f"Path is already being preserved by another process: "
                    f"{self.path}") from error
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None


@contextmanager
def _restore_on_termination():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous_handlers = {}

    def request_exit(signum, _frame):
        raise SystemExit(128 + signum)

    for signal_name in ("SIGTERM", "SIGHUP"):
        signum = getattr(signal, signal_name, None)
        if signum is None:
            continue
        previous_handler = signal.getsignal(signum)
        if previous_handler == signal.SIG_DFL:
            signal.signal(signum, request_exit)
            previous_handlers[signum] = previous_handler

    try:
        yield
    finally:
        for signum, previous_handler in previous_handlers.items():
            if signal.getsignal(signum) is request_exit:
                signal.signal(signum, previous_handler)


def _remove_file_entry(path, *, allow_regular_file):
    if not os.path.lexists(path):
        return
    if os.path.isdir(path) and not os.path.islink(path):
        raise IsADirectoryError(
            f"Expected a file or symlink, but found a directory: {path}")
    if not allow_regular_file and not os.path.islink(path):
        raise RuntimeError(
            f"Refusing to overwrite a regular file while recovering: {path}")
    os.unlink(path)


def _restore_recorded_state(path, backup_path, absent_marker,
                            *, allow_regular_file):
    backup_exists = os.path.lexists(backup_path)
    absent_exists = os.path.lexists(absent_marker)
    if backup_exists and absent_exists:
        raise RuntimeError(
            f"Conflicting preservation state for {path}: both backup and "
            "absent marker exist")

    if backup_exists:
        if os.path.isdir(backup_path) and not os.path.islink(backup_path):
            raise IsADirectoryError(
                f"Expected a backup file or symlink, but found a directory: "
                f"{backup_path}")
        _remove_file_entry(path, allow_regular_file=allow_regular_file)
        os.rename(backup_path, path)
        return True

    if absent_exists:
        if os.path.isdir(absent_marker) or os.path.islink(absent_marker):
            raise RuntimeError(f"Invalid absent marker: {absent_marker}")
        _remove_file_entry(path, allow_regular_file=allow_regular_file)
        os.unlink(absent_marker)
        return True

    return False


def _recover_legacy_state(path):
    parent_dir = os.path.dirname(path)
    basename = os.path.basename(path)
    legacy_dirs = sorted(glob.glob(
        os.path.join(parent_dir, f".{basename}.backup.*")))
    if not legacy_dirs:
        return False
    if len(legacy_dirs) != 1:
        raise RuntimeError(
            f"Multiple legacy backups found for {path}: {legacy_dirs}")

    backup_dir = legacy_dirs[0]
    if not os.path.isdir(backup_dir) or os.path.islink(backup_dir):
        raise RuntimeError(f"Invalid legacy backup directory: {backup_dir}")
    backup_path = os.path.join(backup_dir, "original")

    _remove_file_entry(path, allow_regular_file=False)
    if os.path.lexists(backup_path):
        os.rename(backup_path, path)
    os.rmdir(backup_dir)
    return True


def _create_absent_marker(path):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)


@contextmanager
def preserve_file_entry(path):
    """Temporarily free *path* and reliably restore its original entry."""
    path = os.path.abspath(os.fspath(path))
    parent_dir = os.path.dirname(path)
    basename = os.path.basename(path)
    backup_path = os.path.join(parent_dir,
                               f".{basename}.aisbench-original")
    absent_marker = os.path.join(parent_dir,
                                 f".{basename}.aisbench-absent")
    lock_path = os.path.join(parent_dir, f".{basename}.aisbench-lock")

    with _ExclusiveFileLock(lock_path):
        with _restore_on_termination():
            recovered = _restore_recorded_state(
                path, backup_path, absent_marker, allow_regular_file=False)
            recovered = _recover_legacy_state(path) or recovered
            if recovered:
                logging.warning(
                    "Recovered AISBench dataset left by an interrupted run: %s",
                    path)

            try:
                if os.path.lexists(path):
                    if os.path.isdir(path) and not os.path.islink(path):
                        raise IsADirectoryError(
                            f"Expected a file or symlink, but found a "
                            f"directory: {path}")
                    os.rename(path, backup_path)
                else:
                    _create_absent_marker(absent_marker)
                yield
            finally:
                _restore_recorded_state(
                    path, backup_path, absent_marker,
                    allow_regular_file=True)
