import json
import os

import pytest

import pi_io


def test_atomic_write_replaces_whole_file(tmp_path):
    p = str(tmp_path / "pi.txt")
    pi_io.write_pi_output(p, "31415926", {"x": 1})
    assert open(p).read() == "3.1415926"
    meta = json.load(open(p + ".meta.json"))
    assert meta["digits_saved"] == 7 and len(meta["sha256"]) == 64


def test_failed_write_leaves_old_file_intact_and_no_temp(tmp_path):
    p = str(tmp_path / "pi.txt")
    open(p, "w").write("OLD-COMPLETE-CONTENT")

    def bad_chunks():
        yield b"partial"
        raise RuntimeError("disk full / crash")

    with pytest.raises(RuntimeError):
        pi_io.atomic_write_bytes(p, bad_chunks())
    assert open(p).read() == "OLD-COMPLETE-CONTENT"
    assert [f for f in os.listdir(tmp_path)] == ["pi.txt"]
