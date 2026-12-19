"""Exercise native header parsing and byte budgets, not fake model inference."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def fixture(page):
    data = bytearray(page * 3)
    struct.pack_into('<8sIHH', data, 0, b'STRATA\0\1', 1, 1, 6)
    table = 16 if page == 4096 else 32
    for i in range(6):
        struct.pack_into('<QQ32xI', data, table + i*64,
                         (i+1)*page if i < 2 else 0, page if i < 2 else 0, i)
    return data


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'header.strata'

    def run(expected, data, available, stride=32):
        path.write_bytes(data)
        result = subprocess.run([sys.argv[1], str(path), str(available), '8', str(stride),
                                 '100', '200', '300'], capture_output=True, text=True)
        if result.returncode != expected:
            raise RuntimeError((result.returncode, result.stdout, result.stderr))
        return json.loads(result.stdout) if expected != 2 else None

    for page in [4096, 16384]:
        data = fixture(page)
        exact = len(data) + 600 + 8*32
        report = run(0, data, exact)
        assert report['page_bytes'] == page and report['max_context_by_memory'] == 8
        assert report['section_bytes'] == [page, page, 0, 0, 0, 0]
        assert run(1, data, exact-1)['deficit_bytes'] == 1
        assert run(0, data, exact, 0)['max_context_by_memory'] is None
        run(2, data[:-1], exact)
        run(2, data[:100], exact)
        run(2, data, -1)
        run(2, data, exact, 2**63)
        run(2, b'X'+data[1:], exact)
        struct.pack_into('<Q', data, (16 if page == 4096 else 32)+64, page)
        run(2, data, exact)
    print('Strata preflight: both layouts, limits and malformed inputs OK')
