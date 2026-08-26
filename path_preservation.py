import os
import tempfile
from contextlib import contextmanager


@contextmanager
def preserve_file_entry(path):
    """Temporarily free *path* and restore its original file entry."""
    path = os.path.abspath(os.fspath(path))
    parent_dir = os.path.dirname(path)
    backup_dir = tempfile.mkdtemp(
        prefix=f".{os.path.basename(path)}.backup.",
        dir=parent_dir,
    )
    backup_path = os.path.join(backup_dir, "original")
    original_moved = False
    prepared = False

    try:
        if os.path.lexists(path):
            if os.path.isdir(path) and not os.path.islink(path):
                raise IsADirectoryError(
                    f"Expected a file or symlink, but found a directory: {path}")
            os.rename(path, backup_path)
            original_moved = True
        prepared = True
        yield
    finally:
        if prepared:
            if os.path.lexists(path):
                if os.path.isdir(path) and not os.path.islink(path):
                    raise IsADirectoryError(
                        f"Cannot restore over a directory: {path}")
                os.unlink(path)
            if original_moved:
                os.rename(backup_path, path)
        os.rmdir(backup_dir)
