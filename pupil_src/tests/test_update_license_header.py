"""
(*)~---------------------------------------------------------------------------
Pupil - eye tracking platform
Copyright (C) Pupil Labs

Distributed under the terms of the GNU
Lesser General Public License (LGPL v3.0).
See COPYING and COPYING.LESSER for license details.
---------------------------------------------------------------------------~(*)
"""
import subprocess
import sys
from pathlib import Path

import pytest


def run_header_tool(directory, *args):
    script = Path(__file__).resolve().parents[2] / "update_license_header.py"
    subprocess.run(
        [sys.executable, str(script), "--directory", str(directory), *args],
        check=True,
        capture_output=True,
    )


def test_delete_leaves_file_without_pupil_header_alone(tmp_path):
    path = tmp_path / "source.py"
    original = b'"""A regular module docstring."""\r\nvalue = 1\r\n'
    path.write_bytes(original)

    run_header_tool(tmp_path, "--delete")

    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "extension,opening,closing", [(".py", '"""', '"""'), (".c", "/*", "*/")]
)
def test_update_and_delete_accept_header_spacing(tmp_path, extension, opening, closing):
    path = tmp_path / ("source" + extension)
    source = "value = 1\n" if extension == ".py" else "int value = 1;\n"
    old_header = (
        f"{opening}  \n(*)~-----\nPupil - eye tracking platform\n"
        f"Copyright (C) 2021 Pupil Labs\n-----~(*)  \n{closing}  \n\n"
    )
    path.write_text(old_header + source)

    run_header_tool(tmp_path)

    updated = path.read_text()
    assert updated.count("Pupil - eye tracking platform") == 1
    assert "Copyright (C) Pupil Labs" in updated
    assert updated.endswith(f"{closing}\n{source}")

    path.write_text(old_header + source)
    run_header_tool(tmp_path, "--delete")

    assert path.read_text() == source
