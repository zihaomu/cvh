"""Replay Chromium's 320x192 NV12 bear frame through the optional classifier."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile


def layout(raw, order, y_stride, uv_stride):
    y, uv = raw[:320 * 192], raw[320 * 192:]
    if order == "nv21":
        uv = bytearray(uv)
        uv[::2], uv[1::2] = uv[1::2], uv[::2]

    def rows(plane, stride):
        return b"".join(plane[i:i + 320] + b"\xa5" * (stride - 320)
                        for i in range(0, len(plane), 320))

    return rows(y, y_stride) + rows(uv, uv_stride)


def check(binary, model, raw, frame):
    def run(data, order, ys, uvs, color, error=None, width=320):
        frame.write_bytes(data)
        cmd = [binary, model, frame, "--" + order, str(width), "192", str(ys), str(uvs),
               color, "--verify"]
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
        if error:
            if proc.returncode != 1 or error not in proc.stderr:
                raise RuntimeError((cmd, proc.returncode, proc.stderr))
            return
        if proc.returncode:
            raise RuntimeError((cmd, proc.returncode, proc.stderr))
        fields = dict(entry.split("=", 1) for entry in proc.stdout.split())
        expected = dict(verified_input="150528", verified_scores="1000",
                        kernel="yuv420-f32-scalar", observed_isa="scalar", workspace_bytes="0")
        if not expected.items() <= fields.items():
            raise RuntimeError((cmd, fields))
        return fields["input_checksum"], fields["score_checksum"], fields["top1"]

    results = {}
    for color in ("limited", "full"):
        reference = run(raw, "nv12", 320, 320, color)
        if reference[2] != "289":
            raise RuntimeError((color, reference))
        for order, ys, uvs in (("nv12", 337, 351), ("nv21", 320, 320), ("nv21", 337, 351)):
            if run(layout(raw, order, ys, uvs), order, ys, uvs, color) != reference:
                raise RuntimeError((order, ys, uvs, color))
        results[color] = reference
        print(binary, color, "four layouts matched", reference)

    # Check range semantics independently of the scene's winning class.
    neutral = bytes([128]) * (320 * 96)
    black = run(bytes(320 * 192) + neutral, "nv12", 320, 320, "full")
    studio = run(bytes([16]) * (320 * 192) + neutral, "nv12", 320, 320, "limited")
    if black != studio or results["limited"][0] == results["full"][0]:
        raise RuntimeError("Range mismatch")
    run(raw[:-1], "nv12", 320, 320, "limited", "one complete frame")
    run(raw + b"\x00", "nv12", 320, 320, "limited", "one complete frame")
    run(raw, "nv12", 320, 320, "limited", "even dimensions", width=319)
    run(raw, "nv12", 320, 320, "limited", "positive integer", width=2**31)
    run(raw, "nv12", 319, 320, "limited", "strides")
    run(raw, "nv21", 320, 319, "limited", "strides")
    run(raw, "nv12", 320, 320, "auto", "range")
    return results


if __name__ == "__main__":
    model, fixture, optimized, scalar = sys.argv[1:]
    raw = Path(fixture).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "dfba671f42eacfa1ee78202d9f40458f401335bc7260dfb5789b756844974e62":
        raise SystemExit("Unexpected NV12 fixture")
    with tempfile.TemporaryDirectory() as directory:
        frame = Path(directory) / "frame.yuv"
        if check(optimized, model, raw, frame) != check(scalar, model, raw, frame):
            raise SystemExit("Optimization modes differ")
