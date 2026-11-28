#!/usr/bin/env python3
"""NumPy mixed-precision EMA and irrecoverable attribute-bit diagnostics."""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

import numpy as np
import s007_matrix as old
from s010_builtin_compare import original_cases
from s013_cases import make_case, inputs_for
from s013_probe import ROOT, SOURCES, dump, compare_all, isolated_system_env, run_one
from s015_experiment import output_hashes
from s015_prepare import require_destination, sha256, OUTPUT_ANCHOR
from s018_precision import prepare as prepare_s018, production_check, render as render_s018, jobs as prior_jobs

POLICIES = ("F_api_float", "R_shortest_decimal")
KERNEL = "op_kernel/sync_batch_norm_gather_stats.h"
HOST = "op_host/sync_batch_norm_gather_stats_tiling.cpp"
DATA = "op_kernel/sync_batch_norm_gather_stats_tiling_data.h"
EXTRAS = ("op_kernel/s018_ieee.h", "op_kernel/s019_ieee64.h", "op_host/s019_attr.h")


def shortest(value):
    # Match the host's %g round-trip search exactly for the audited attributes.
    number = np.float32(value)
    if not np.isfinite(number):
        return float(number)
    for precision in range(1, 10):
        text = format(float(number), f".{precision}g")
        if np.float32(text).view(np.uint32) == number.view(np.uint32):
            return float(text)
    raise ValueError("no round-trip decimal")


def policy_momentum(value, policy):
    return float(np.float32(value)) if policy == POLICIES[0] else shortest(value)


def fixtures(output):
    output.mkdir(parents=True, exist_ok=False)
    # This experiment emulates the observed NumPy-1.x promotion, not a guessed all-double EMA.
    term_dtype = (np.float64(.9) * np.array([1], np.float32)).dtype
    if term_dtype != np.float32:
        raise RuntimeError(f"reference promotion changed under NumPy {np.__version__}: old term={term_dtype}")
    records = []
    def add(var, old_var, count, momentum):
        n, m = np.float64(count), np.float64(momentum)
        with np.errstate(all="ignore"):
            factor = n / (n - 1) if count != 1 else np.float64(np.inf)
            expected = np.float32(factor * m * np.float64(var) + np.float64(1 - m) * old_var)
        bits64 = struct.unpack("<Q", struct.pack("<d", float(m)))[0]
        for v, vr, e in zip(var, old_var, expected):
            records.append(struct.pack("<IIqQI", int(v.view(np.uint32)), int(vr.view(np.uint32)),
                                       int(count), bits64, int(e.view(np.uint32))))
    rng = np.random.default_rng(20261128)
    momenta = [0., .1, .3, .5, .9, .999999, 1., 1.000001, -.1, float(np.float32(.1)), 1e-6,
               float(np.finfo(np.float32).max)]
    for n in [0, 1, 2, 3, 7, 100, 257, 65535, 16777217, 2**40+1, 2**53+1, 2**63-1]:
        for m in momenta:
            var = rng.uniform(-1000, 1000, 129).astype(np.float32)
            vr = rng.uniform(-1000, 1000, 129).astype(np.float32)
            var[:8] = [0., -0., np.inf, -np.inf, np.nan, np.finfo(np.float32).tiny,
                       np.nextafter(np.float32(0), np.float32(1)), np.finfo(np.float32).max]
            add(var, vr, n, m)
    case, data = next(original_cases())
    q = old.reference._q16
    n, m = np.float64(data["sample_count"][0]), np.float64(case["momentum"])
    bm = np.float32(q(data["total_sum"]).reshape(-1) / np.float32(n))
    var = np.float32(q(data["total_square_sum"]).reshape(-1) / np.float32(n) - np.float32(bm * bm))
    vr = q(data["variance"])
    for mom in (m, np.float64(np.float32(m))):
        add(var, vr, int(n), mom)
    path = output / "numpy-fixtures.bin"
    path.write_bytes(b"".join(records))
    gold = old.golden(case, data)[3]
    full_double = q(np.float32(n/(n-1)*m*np.float64(var)+(1-m)*vr.astype(np.float64)))
    api_case = dict(case, momentum=float(np.float32(m)))
    api_gold = old.golden(api_case, data)[3]
    report = dict(numpy_version=np.__version__, old_term_dtype=str(term_dtype), fixture_records=len(records),
        fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        all_double_vs_actual_reference_half=int(np.count_nonzero(full_double != gold)),
        api_double_vs_literal_reference_half=int(np.count_nonzero(api_gold != gold)),
        same_API_float_bits=f"0x{int(np.float32(m).view(np.uint32)):08x}",
        literal_momentum=float(m), promoted_momentum=float(np.float32(m)),
        policy_limit="Original Python momentum is not recoverable from a float32 API attribute; shortest is a diagnostic policy.")
    dump(output / "cpu-audit.json", report)
    print(json.dumps(report, indent=2), flush=True)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("source anchor missing or ambiguous: " + old[:70])
    return text.replace(old, new)


def render_kernel(source):
    text = render_s018(source)
    text = replace_once(text, "#undef S018_IEEE_INLINE\n", "#undef S018_IEEE_INLINE\n"
        '#define S019_IEEE_INLINE __aicore__ inline\n#include "s019_ieee64.h"\n#undef S019_IEEE_INLINE\n')
    if text.count("SumSampleCount() const") != 2:
        raise ValueError("count signatures changed")
    text = text.replace("SumSampleCount() const", "SumSampleCount()")
    text = replace_once(text, "    float sampleCount_ = 0.0f;\n",
        "    float sampleCount_ = 0.0f;\n    int64_t countExact_ = 0;\n    uint64_t momentum64_ = 0;\n")
    text = replace_once(text, "    momentum_ = BitsToFloat(tilingData->momentumBits);\n",
        "    momentum_ = BitsToFloat(tilingData->momentumBits);\n"
        "    momentum64_ = static_cast<uint64_t>(tilingData->momentum64Bits);\n")
    text = replace_once(text, "    return static_cast<float>(acc);\n",
        "    countExact_ = acc;\n    return static_cast<float>(acc);\n")
    text = replace_once(text, """    const float oneMinus = 1.0f - momentum_;
    const float unbias = (n == 1.0f) ? PositiveInf() : (n / (n - 1.0f));
    const float unbiasMom = unbias * momentum_;
""", """    const uint64_t count64 = S019Ieee::FromInt64(countExact_);
    const uint64_t one64 = static_cast<uint64_t>(0x3ff00000u) << 32;
    const uint64_t unbias64 = S019Ieee::Divide(count64, S019Ieee::Add(count64, one64 | S019Ieee::SIGN));
    const uint64_t coefficient64 = S019Ieee::Multiply(unbias64, momentum64_);
    const uint64_t oneMinus64 = S019Ieee::Add(one64, momentum64_ ^ S019Ieee::SIGN);
    const float oneMinus = S019Ieee::ToFloat(oneMinus64);
""")
    text = replace_once(text, """    Muls(var, var, oneMinus, calcCount);
    Muls(load, accSq, unbiasMom, calcCount);
    Add(var, var, load, calcCount);
""", """    // S019: reproduce the observed mixed fp32/fp64 NumPy EMA step by step.
    {
        event_t readReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readReady);
        WaitFlag<HardEvent::V_S>(readReady);
        for (int32_t i = 0; i < len; ++i) {
            var.SetValue(i, S019Ieee::Variance(coefficient64, oneMinus64, accSq.GetValue(i), var.GetValue(i)));
        }
        event_t writeReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeReady);
        WaitFlag<HardEvent::S_V>(writeReady);
    }
""")
    if text.count(OUTPUT_ANCHOR) != 1:
        raise ValueError("output quantization changed")
    return text


def render_host(source, policy):
    text = replace_once(source, '#include <cstring>\n', '#include <cstring>\n#include "s019_attr.h"\n')
    flag = "true" if policy == POLICIES[1] else "false"
    return replace_once(text, "    tiling->epsBits = FloatToBits(eps);\n",
        "    tiling->epsBits = FloatToBits(eps);\n"
        f"    tiling->momentum64Bits = static_cast<int64_t>(S019Attr::MomentumBits(momentum, {flag}));\n")


def render_data(source):
    return replace_once(source, "\n};\n", "\n    int64_t momentum64Bits = 0; // S019 diagnostic policy\n};\n")


def prepare(destination):
    root = require_destination(destination)
    root.mkdir(parents=True)
    manifest = dict(formal_sources=production_check(), baseline="140dbdf", variants={}, scope="diagnostic only")
    for policy in POLICIES:
        project = root / policy
        prepare_s018(project)
        for path, content in ((KERNEL, render_kernel((ROOT / KERNEL).read_text(encoding="utf-8"))),
                              (HOST, render_host((ROOT / HOST).read_text(encoding="utf-8"), policy)),
                              (DATA, render_data((ROOT / DATA).read_text(encoding="utf-8")))):
            (project / path).write_text(content, encoding="utf-8", newline="\n")
        shutil.copy2(ROOT / "tests/s019_ieee64.h", project / EXTRAS[1])
        shutil.copy2(ROOT / "tests/s019_attr.h", project / EXTRAS[2])
        patch = "".join("".join(difflib.unified_diff((ROOT / p).read_text(encoding="utf-8").splitlines(True),
             (project / p).read_text(encoding="utf-8").splitlines(True), fromfile="S008/"+p,tofile=policy+"/"+p))
             for p in (KERNEL, HOST, DATA))
        (project / "s019.patch").write_text(patch, encoding="utf-8", newline="\n")
        manifest["variants"][policy] = dict(project=str(project), files={p: sha256(project / p) for p in (*SOURCES, *EXTRAS)})
        dump(project / "manifest.json",dict(policy=policy,baseline="140dbdf",**manifest["variants"][policy]))
    dump(root / "manifest.json", manifest)
    verify(manifest)
    return manifest


def verify(manifest):
    production_check()
    if set(manifest["variants"]) != set(POLICIES):
        raise ValueError("both attribute policies are required")
    for policy, entry in manifest["variants"].items():
        project = Path(entry["project"])
        for p, expected in entry["files"].items():
            if sha256(project / p) != expected:
                raise ValueError("candidate changed: " + policy + "/" + p)
        expected = {KERNEL: render_kernel((ROOT / KERNEL).read_text(encoding="utf-8")),
                    HOST: render_host((ROOT / HOST).read_text(encoding="utf-8"), policy),
                    DATA: render_data((ROOT / DATA).read_text(encoding="utf-8"))}
        if any((project / p).read_text(encoding="utf-8") != text for p,text in expected.items()):
            raise ValueError("candidate is not the expected controlled source")
        for source, target in (("tests/s018_ieee.h", EXTRAS[0]), ("tests/s019_ieee64.h", EXTRAS[1]),
                               ("tests/s019_attr.h", EXTRAS[2])):
            if sha256(ROOT / source) != sha256(project / target):
                raise ValueError("candidate helper differs from the host-tested helper")


def cases(output):
    for case, data in prior_jobs(output):
        yield dict(case, role="regression"), data
    _, data = next(original_cases())
    for label,m in (("collision_literal", .1), ("collision_promoted_f32", float(np.float32(.1)))):
        yield make_case(label,dtype="f32",c=15,momentum=m) | {"role":"collision_probe"}, data
    for dtype in ("f16", "f32"):
        for m in (.9, .999999, 1.000001):
            case = make_case(f"attr_{m}_{dtype}",dtype=dtype,momentum=m)
            data = inputs_for(case)
            data["total_sum"].fill(0)
            data["total_square_sum"].fill(0)
            for k in ("mean", "variance"):
                data[k][:] = np.resize(np.arange(1,9),case["c"]).astype(data[k].dtype)
            yield dict(case,role="attribute_regression"), data


def environment(project, output):
    env = isolated_system_env(Path(os.environ["ASCEND_HOME_PATH"]).resolve(), output / "environment", "original")
    vendor = project / "build/packages/vendors/sync_batch_norm_gather_stats_custom"
    env["ASCEND_CUSTOM_OPP_PATH"] = str(vendor)
    env["LD_LIBRARY_PATH"] = str(vendor / "op_api/lib") + os.pathsep + env["LD_LIBRARY_PATH"]
    env["S013_PROBE_TENSOR_MODE"] = "guarded"
    return env


def probe(manifest, policy, runner, output):
    verify(manifest)
    project = Path(manifest["variants"][policy]["project"]).resolve()
    env = environment(project, output)
    rows = {}
    for case,data in cases(output):
        folder = output / "cases" / case["name"]
        meta, values = run_one(case,data,folder,runner,env)
        row = dict(case=case,run=meta,api_momentum_bits=f"0x{int(np.float32(case['momentum']).view(np.uint32)):08x}")
        if values is not None:
            if not Path(meta["library"]).resolve().is_relative_to(project):
                raise RuntimeError("wrong candidate library")
            row["vs_original_reference"] = compare_all(values,old.golden(case,data))
            interpreted = dict(case,momentum=policy_momentum(case["momentum"],policy))
            row["vs_policy_reference"] = compare_all(values,old.golden(interpreted,data))
            row["output_hashes"] = output_hashes(folder)
        rows[case["name"]] = row
        dump(output / "results.json",rows)
        print(policy+"/"+case["name"]+" "+json.dumps(dict(status=meta["status"],
            original={n:c["mismatched"] for n,c in row.get("vs_original_reference",{}).items()},
            policy={n:c["mismatched"] for n,c in row.get("vs_policy_reference",{}).items()})),flush=True)
    errors = [n for n,r in rows.items() if r["run"]["status"]!="EXECUTED" or r["run"].get("guards")!="OK"]
    zero = lambda key,r: len(r.get(key,{}))==4 and all(c["mismatched"]==0 for c in r[key].values())
    required = [r for r in rows.values() if r["case"]["role"]!="collision_probe"]
    collisions = [rows.get(n,{}) for n in ("collision_literal","collision_promoted_f32")]
    summary = dict(status="DIAGNOSTIC_ONLY",policy=policy,cases=len(rows),errors=errors,
        required_original_reference_zero=bool(required) and all(zero("vs_original_reference",r) for r in required),
        all_policy_reference_zero=all(zero("vs_policy_reference",r) for r in rows.values()),
        colliding_API_outputs_identical=(collisions[0].get("output_hashes") is not None and
            collisions[0].get("output_hashes")==collisions[1].get("output_hashes")),
        platform_WA="UNRESOLVED",formal_baseline="140dbdf")
    dump(output / "summary.json",summary)
    verify(manifest)
    print(json.dumps(summary,indent=2),flush=True)
    return 2 if (errors or len(rows)!=15 or not summary['all_policy_reference_zero'] or
                 not summary['colliding_API_outputs_identical']) else 0


def matrix(manifest,runner,output,probes):
    verify(manifest)
    control = json.loads((probes / POLICIES[1] / "summary.json").read_text(encoding="utf-8"))
    if control["errors"] or not control["required_original_reference_zero"]:
        raise RuntimeError("STOP: shortest-decimal small regression did not pass; no broad matrix executed")
    project = Path(manifest["variants"][POLICIES[1]]["project"]).resolve()
    env = environment(project,output)
    rows={}
    for index,case in enumerate(old.cases()):
        result=old.run_case(case,index,output / "cases",runner,env)
        rows[case["name"]]=result
        dump(output / "results.json",rows)
        print(f"MATRIX {index+1}/157 {case['name']}: {result['status']}",flush=True)
    summary=dict(status="REFERENCE_REGRESSION_ONLY",counts={s:sum(r['status']==s for r in rows.values())
        for s in ("PASS","FAIL","ERROR","PROBE")},failures={n:r for n,r in rows.items() if r['status'] in ('FAIL','ERROR')},
        platform_WA="UNRESOLVED",attribute_policy="shortest decimal diagnostic; original Python values not recoverable")
    dump(output / "summary.json",summary)
    verify(manifest)
    print(json.dumps(summary,indent=2),flush=True)
    return 2 if summary['counts']['FAIL'] or summary['counts']['ERROR'] else 0


def main():
    parser=argparse.ArgumentParser()
    act=parser.add_mutually_exclusive_group(required=True)
    act.add_argument('--fixtures',type=Path)
    act.add_argument('--prepare',type=Path)
    act.add_argument('--probe',choices=POLICIES)
    act.add_argument('--matrix',action='store_true')
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--runner',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--probes',type=Path)
    args=parser.parse_args()
    if args.fixtures:
        fixtures(require_destination(args.fixtures))
        return 0
    if args.prepare:
        print(json.dumps(prepare(args.prepare),indent=2))
        return 0
    if not args.manifest or not args.runner or not args.output:
        parser.error('--probe/--matrix require --manifest --runner --output')
    out=require_destination(args.output)
    out.mkdir(parents=True)
    m=json.loads(args.manifest.read_text(encoding='utf-8'))
    if args.probe: return probe(m,args.probe,args.runner.resolve(),out)
    if not args.probes: parser.error('--matrix requires --probes')
    return matrix(m,args.runner.resolve(),out,args.probes)


if __name__=='__main__':
    raise SystemExit(main())
