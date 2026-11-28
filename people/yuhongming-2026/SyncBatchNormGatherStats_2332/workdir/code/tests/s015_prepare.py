#!/usr/bin/env python3
"""Generate four S008-derived diagnostic projects without editing production."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from s013_probe import ROOT, SOURCES, dump, source_manifest

KERNEL = Path("op_kernel/sync_batch_norm_gather_stats.h")
BASELINE_BLOB = "570c1b4c94278b1b4d9bc01022cdb8c53c7d1170"
VARIANTS = {
    "A_qin_qout": (True, True),
    "B_nativein_qout": (False, True),
    "C_qin_nativeout": (True, False),
    "D_nativein_nativeout": (False, False),
}
INPUT_ANCHOR = "        QuantFp16Vec(dst, len);\n"
OUTPUT_ANCHOR = """    QuantFp16Vec(accSum, len);
    QuantFp16Vec(tmp, len);
    QuantFp16Vec(mean, len);
    QuantFp16Vec(var, len);
"""


def canonical_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256(path):
    return hashlib.sha256(canonical_bytes(path)).hexdigest()


def render(source, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown variant")
    if source.count(INPUT_ANCHOR) != 1 or source.count(OUTPUT_ANCHOR) != 1:
        raise ValueError("S008 quantization anchors missing or ambiguous")
    qin, qout = VARIANTS[variant]
    result = source
    if not qin:
        # This anchor is already inside the T=float branch of LoadQuantized.
        result = result.replace(INPUT_ANCHOR, "        // S015: retain native float32 input values.\n")
    if not qout:
        # Preserve every half instantiation, including new_* float outputs.
        wrapped = "    if constexpr (!std::is_same<T, float>::value) {\n"
        wrapped += "".join("    " + line for line in OUTPUT_ANCHOR.splitlines(keepends=True))
        wrapped += "    }\n"
        result = result.replace(OUTPUT_ANCHOR, wrapped)
    return result


def require_destination(target):
    allowed = ROOT / "samples/build"
    for ancestor in (ROOT / "samples", allowed):
        if ancestor.is_symlink():
            raise ValueError("samples/build must not redirect writes through a symlink")
    resolved = target.resolve()
    if resolved == allowed.resolve() or not resolved.is_relative_to(allowed.resolve()):
        raise ValueError("destination must be a new directory below this task's samples/build")
    if resolved.exists():
        raise FileExistsError(str(resolved))
    return resolved


def prepare(target):
    target = require_destination(target)
    baseline = source_manifest()
    if not all(row["matches_s008"] for row in baseline.values()):
        raise RuntimeError("production's seven sources do not match S008")
    if baseline[str(KERNEL).replace("\\", "/")]["git_blob"] != BASELINE_BLOB:
        raise RuntimeError("unexpected S008 kernel blob")
    source = (ROOT / KERNEL).read_text(encoding="utf-8")
    payload = []
    ignored = {"build", "build_out", ".git", "__pycache__", ".pytest_cache"}
    # Keep the complete source project, as in the successful S011 preparation;
    # exclude every build directory, including the destination's parent tree.
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = [name for name in dirs if name not in ignored]
        for name in dirs + files:
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"source symlink is not copied: {path}")
        payload.extend(Path(directory) / name for name in files if not name.endswith(".pyc"))
    target.mkdir(parents=True)
    manifest = dict(baseline="140dbdf", baseline_kernel_blob=BASELINE_BLOB,
                    scope="diagnostic copies only; no automatic production promotion", source_manifest=baseline,
                    variants={})
    for name, (qin, qout) in VARIANTS.items():
        project = target / name
        project.mkdir()
        for path in payload:
            destination = project / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        variant = render(source, name)
        if name != "A_qin_qout":
            (project / KERNEL).write_text(variant, encoding="utf-8", newline="\n")
        differences = [str(path.relative_to(ROOT)).replace("\\", "/") for path in payload
                       if canonical_bytes(path) != canonical_bytes(project / path.relative_to(ROOT))]
        expected = [] if name == "A_qin_qout" else [KERNEL.as_posix()]
        if differences != expected:
            raise RuntimeError(f"unexpected changed files in {name}: {differences}")
        patch = "".join(difflib.unified_diff(source.splitlines(keepends=True), variant.splitlines(keepends=True),
                                           fromfile="S008/" + KERNEL.as_posix(), tofile=name + "/" + KERNEL.as_posix()))
        (project / "variant.patch").write_text(patch, encoding="utf-8", newline="\n")
        manifest["variants"][name] = dict(project=str(project), f32_input_quantized=qin,
            f32_output_quantized=qout, f16_policy="identical to S008", changed_files=differences,
            files={str(path.relative_to(ROOT)).replace("\\", "/"): sha256(project / path.relative_to(ROOT))
                   for path in payload})
    if source_manifest() != baseline:
        raise RuntimeError("production sources changed during preparation")
    dump(target / "manifest.json", manifest)
    return manifest


def verify(manifest):
    if set(manifest["variants"]) != set(VARIANTS):
        raise ValueError("four variants are required")
    for name, entry in manifest["variants"].items():
        if (entry["f32_input_quantized"], entry["f32_output_quantized"]) != VARIANTS[name]:
            raise ValueError("variant policy mismatch")
        for relative, expected in entry["files"].items():
            if sha256(Path(entry["project"]) / relative) != expected:
                raise ValueError(f"variant source changed: {name}/{relative}")
    if not all(row["matches_s008"] for row in source_manifest().values()):
        raise RuntimeError("production sources no longer match S008")


def self_test():
    allowed = ROOT / "samples/build"
    allowed.mkdir(parents=True, exist_ok=True)
    before = source_manifest()
    with tempfile.TemporaryDirectory(prefix="s015-prepare-", dir=allowed) as temp:
        target = Path(temp) / "projects"
        manifest = prepare(target)
        verify(manifest)
        try:
            prepare(target)
            raise AssertionError("existing destination accepted")
        except FileExistsError:
            pass
        try:
            require_destination(ROOT / "op_kernel/s015-invalid")
            raise AssertionError("out-of-scope destination accepted")
        except ValueError:
            pass
        changed = Path(manifest["variants"]["D_nativein_nativeout"]["project"]) / KERNEL
        changed.write_text(changed.read_text(encoding="utf-8") + "\n// fault injection\n", encoding="utf-8")
        try:
            verify(manifest)
            raise AssertionError("modified variant accepted")
        except ValueError:
            pass
    assert source_manifest() == before
    print("SELF-TEST PASS: four real isolated copies, bounded destinations, immutable source checks; NO CANN BUILD OR DEVICE RUN")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.destination is None:
        parser.error("destination is required")
    manifest = prepare(args.destination)
    print("Prepared " + ", ".join(manifest["variants"]))
    print("Manifest: " + str(args.destination / "manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
