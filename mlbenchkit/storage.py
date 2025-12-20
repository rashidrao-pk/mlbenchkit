import os
import time
import tempfile
import hashlib


def disk_benchmark(file_size_mb=1024, block_size_kb=1024, do_fsync=True, directory=None):
    """
    Simple sequential write/read benchmark.

    - file_size_mb: total file size written/read
    - block_size_kb: IO block size
    - do_fsync: flush to disk to reduce OS cache cheating (slower but more real)
    - directory: folder to run test in (default: temp dir)
    """
    block_size = block_size_kb * 1024
    total_bytes = file_size_mb * 1024 * 1024
    n_blocks = total_bytes // block_size

    if directory is None:
        directory = tempfile.gettempdir()

    path = os.path.join(directory, f"mlbenchkit_disk_test_{os.getpid()}.bin")

    data = os.urandom(block_size)

    # --- Write ---
    t0 = time.perf_counter()
    with open(path, "wb", buffering=0) as f:
        for _ in range(n_blocks):
            f.write(data)
        if do_fsync:
            f.flush()
            os.fsync(f.fileno())
    t1 = time.perf_counter()

    write_s = t1 - t0
    write_mb_s = file_size_mb / write_s if write_s > 0 else None

    # --- Read ---
    t2 = time.perf_counter()
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    t3 = time.perf_counter()

    read_s = t3 - t2
    read_mb_s = file_size_mb / read_s if read_s > 0 else None

    # cleanup
    try:
        os.remove(path)
    except Exception:
        pass

    return {
        "name": "disk_benchmark",
        "file_size_mb": file_size_mb,
        "block_size_kb": block_size_kb,
        "fsync": do_fsync,
        "write_seconds": write_s,
        "write_mb_s": write_mb_s,
        "read_seconds": read_s,
        "read_mb_s": read_mb_s,
        "checksum_sha256": h.hexdigest()[:16],  # short checksum to confirm read
    }
