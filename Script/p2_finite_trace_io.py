"""Channel order and verified pickle output shared by finite CODE V collectors."""

import os
import pickle
from uuid import uuid4

import numpy as np


NAMES = ("p1y1", "p1y2", "p1x1", "p1x2", "p2y1", "p2y2", "p2x1", "p2x2")
FIELDS = (1,)
CHANNELS = [(zoom, field, f"{name}f{field}") for zoom, name in enumerate(NAMES, 1)
            for field in FIELDS]


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def write_pickle(path, data):
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        saved = read_pickle(temporary)
        if saved.keys() != data.keys() or saved["metadata"] != data["metadata"]:
            raise ValueError(f"Pickle metadata mismatch for {path}")
        for key in data.keys() - {"metadata"}:
            if not np.array_equal(saved[key], data[key], equal_nan=True):
                raise ValueError(f"Pickle round-trip mismatch for {key}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
