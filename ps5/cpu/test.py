"""Offline checks for the portable CPU decoder. No model download, stdlib only.

Builds a sparse container with the exact ps5_smol2_f32_v1 layout and zero weights.
Zero weights give zero logits, so the greedy decoder must emit token 0 and stop.
It also checks that malformed containers and arguments are rejected.
"""
import os, struct, subprocess, sys, tempfile
from pathlib import Path

decode = Path(sys.argv[1]).resolve()

# Dimensions from ps5/cpu/decode.cpp (SmolLM2-135M layout).
D, H, V, NL = 576, 1536, 49152, 30
QKV = D + 384
STRIDE = 2 * D + D * (QKV + D + 3 * H)
WORDS = V * D + D + NL * STRIDE
SECTION_BYTES = WORDS * 4
assert SECTION_BYTES == 538060032, SECTION_BYTES  # matches pack.py output size minus 8192


def header(section_len=SECTION_BYTES, magic=b'STRATA\0\1'):
    h = bytearray(4096)
    struct.pack_into('<8sIHH', h, 0, magic, 1, 1, 6)
    entries = [(4096, 0, 0), (8192, section_len, 1)] + [(0, 0, 0)] * 4
    for i, (off, length, sid) in enumerate(entries):
        struct.pack_into('<QQ32sI', h, 16 + 64 * i, off, length, b'\0' * 32, sid)
    return bytes(h)


def container(path, section_len=SECTION_BYTES, magic=b'STRATA\0\1'):
    with open(path, 'wb') as f:
        f.write(header(section_len, magic))
        f.truncate(8192 + section_len)  # sparse zero weights


def run(args):
    return subprocess.run([str(decode), '', *map(str, args)], capture_output=True, text=True)


with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
    good = Path(tmp) / 'zero.strata'
    container(good)
    r = run([good, 3, 6403])
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ['token 0 logit 0'], r.stdout

    bad_magic = Path(tmp) / 'magic.strata'
    container(bad_magic, magic=b'NOTSTRAT')
    assert run([bad_magic, 1, 1]).returncode == 1

    short = Path(tmp) / 'short.strata'
    container(short, section_len=SECTION_BYTES - 4)
    assert run([short, 1, 1]).returncode == 1

    assert run([good, 0, 1]).returncode == 1          # count must be positive
    assert run([good, 1, 49152]).returncode == 1      # token id out of range
    assert run([good, 1, 'x']).returncode == 1        # non-numeric token
    assert run([good, 200, 1]).returncode == 1        # exceeds 128-token context
    assert subprocess.run([str(decode)], capture_output=True).returncode == 1

print('cpu decoder offline checks: OK')
