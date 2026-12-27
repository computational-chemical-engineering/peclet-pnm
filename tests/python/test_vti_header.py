"""Contract: SDFReader.read_vti refuses a header with missing or unreadable numbers.

Before the check, such a header left the grid size, origin or spacing partly unset.

Run: PYTHONPATH=<build> python -m pytest -q tests/python/test_vti_header.py
"""
import struct

import numpy as np
import pytest
from peclet import pnm

EXTENT, ORIGIN, SPACING = "0 3 0 2 0 1", "0.5 1.5 2.5", "0.1 0.2 0.3"  # 4 x 3 x 2 points


def _write(path, extent=EXTENT, origin=ORIGIN, spacing=SPACING):
    values = np.arange(24, dtype=np.float32)
    attrs = [f'{k}="{v}"' for k, v in
             (("WholeExtent", extent), ("Origin", origin), ("Spacing", spacing)) if v is not None]
    head = (f'<VTKFile type="ImageData" header_type="UInt64"><ImageData {" ".join(attrs)}>'
            '</ImageData><AppendedData encoding="raw">_')
    path.write_bytes(head.encode() + struct.pack("<Q", values.nbytes) + values.tobytes())
    return str(path), values


def test_valid_header(tmp_path):
    name, values = _write(tmp_path / "a.vti")
    sdf, origin_zyx, spacing_zyx = pnm.SDFReader.read_vti(name)
    assert sdf.shape == (2, 3, 4)
    assert np.array_equal(sdf.ravel(), values)
    assert origin_zyx == [2.5, 1.5, 0.5]
    assert np.allclose(spacing_zyx, [0.3, 0.2, 0.1], rtol=1e-7)


def test_absent_origin_is_zero(tmp_path):
    name, _ = _write(tmp_path / "a.vti", origin=None)
    assert pnm.SDFReader.read_vti(name)[1] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("attrs, match", [
    ({"extent": "0 3 0 2"}, "WholeExtent"),
    ({"extent": "0 3 0 2 0 x"}, "WholeExtent"),
    ({"extent": "0 3 0 2 1 0"}, "WholeExtent"),
    ({"origin": "0.5 1.5"}, "Origin"),
    ({"spacing": "0.1"}, "Spacing"),
    ({"spacing": "0.1 a 0.3"}, "Spacing"),
    ({"spacing": None}, "Spacing"),
])
def test_malformed_header_is_refused(tmp_path, attrs, match):
    name, _ = _write(tmp_path / "a.vti", **attrs)
    with pytest.raises(RuntimeError, match=f"VTI header.*{match}|{match} in VTI header"):
        pnm.SDFReader.read_vti(name)
