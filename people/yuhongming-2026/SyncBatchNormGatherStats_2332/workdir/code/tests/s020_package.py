#!/usr/bin/env python3
"""Freeze the tested S019 R into seven self-contained files; no arithmetic changes."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import s007_matrix as old
from s013_cases import make_case
from s013_probe import ROOT, TOPIC, SOURCES, dump, compare_all, run_one
from s015_experiment import output_hashes, read_outputs
from s015_prepare import require_destination
from s017_audit_existing import require_input_identity
from s018_precision import production_check
import s019_variance as prior

RUN = "20261128T063708Z-5103"
REVIEW = ROOT.parents[1] / "deliverables/S020_R_PRECISION_REVIEW"
POLICY = "R_shortest_decimal"


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def original_sources():
    evidence = json.loads((TOPIC / "explorations/logs/EXP_S019" / RUN / "parsed-console.json").read_text(encoding="utf-8"))
    if evidence["matrix"]["counts"] != dict(PASS=145, FAIL=0, ERROR=0, PROBE=12):
        raise ValueError("required S019 regression evidence missing")
    production_check()
    payload = {p: normalized(ROOT / p).decode("utf-8") for p in SOURCES}
    payload[prior.KERNEL] = prior.render_kernel((ROOT / prior.KERNEL).read_text(encoding="utf-8"))
    payload[prior.HOST] = prior.render_host((ROOT / prior.HOST).read_text(encoding="utf-8"), POLICY)
    payload[prior.DATA] = prior.render_data((ROOT / prior.DATA).read_text(encoding="utf-8"))
    for source, target in (("tests/s018_ieee.h", prior.EXTRAS[0]), ("tests/s019_ieee64.h", prior.EXTRAS[1]),
                           ("tests/s019_attr.h", prior.EXTRAS[2])):
        payload[target] = normalized(ROOT / source).decode("utf-8")
    expected = evidence["manifest"]["variants"][POLICY]["files"]
    if set(payload) != set(expected) or any(digest(text.encode()) != expected[p] for p,text in payload.items()):
        raise ValueError("local rendering differs from the cloud-tested S019 R sources")
    return payload, expected


def composed_sources():
    source, expected = original_sources()
    result = {p: source[p] for p in SOURCES}
    helper64 = prior.replace_once(source[prior.EXTRAS[1]], '#include "s018_ieee.h"\n',
                                  "// S020: the same binary32 helper is already inlined above.\n")
    for name, body in (("s018_ieee.h", source[prior.EXTRAS[0]]), ("s019_ieee64.h", helper64)):
        result[prior.KERNEL] = prior.replace_once(result[prior.KERNEL], f'#include "{name}"\n',
            f"// BEGIN S020 inline {name}\n" + body + f"\n// END S020 inline {name}\n")
    result[prior.HOST] = prior.replace_once(result[prior.HOST], '#include "s019_attr.h"\n',
        "// BEGIN S020 inline s019_attr.h\n" + source[prior.EXTRAS[2]] + "\n// END S020 inline s019_attr.h\n")
    for path, text in result.items():
        if re.search(r'^\s*#\s*include\s*["<]s0(?:18|19)_', text, re.M):
            raise ValueError("external diagnostic helper dependency remains: " + path)
    return result, expected


def freeze():
    if REVIEW.exists():
        raise FileExistsError(str(REVIEW))
    payload, source_hashes = composed_sources()
    REVIEW.mkdir(parents=True)
    for rel, content in payload.items():
        path = REVIEW / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    manifest = dict(policy=POLICY, tested_source_run=RUN, formal_baseline="140dbdf",
        algorithm="Unchanged S019 R; only helper includes expanded into the seven source files",
        tested_original_sha256=source_hashes, files={p:digest(v.encode()) for p,v in payload.items()},
        platform_status="UNVERIFIED", equivalence_status="See EXP_S020 logs; not asserted by source freeze",
        limitations="Shortest-decimal interpretation cannot recover arbitrary original Python momentum values.")
    dump(REVIEW / "MANIFEST.json", manifest)
    verify_review()
    return manifest


def verify_review():
    payload, expected = composed_sources()
    manifest = json.loads((REVIEW / "MANIFEST.json").read_text(encoding="utf-8"))
    if set(manifest["files"]) != set(SOURCES) or manifest["tested_original_sha256"] != expected:
        raise ValueError("review manifest does not describe the tested seven-file candidate")
    for p, text in payload.items():
        if normalized(REVIEW / p) != text.encode() or digest(text.encode()) != manifest["files"][p]:
            raise ValueError("frozen candidate changed: " + p)
    return manifest


def prepare(destination):
    manifest = verify_review()
    # Use the formal source scaffold, with exactly the seven delivered sources overlaid.
    target = require_destination(destination)
    ignored = {"build", "build_out", ".git", "__pycache__", ".pytest_cache"}
    for folder,dirs,files in os.walk(ROOT,followlinks=False):
        dirs[:] = [p for p in dirs if p not in ignored]
        if any((Path(folder)/p).is_symlink() for p in dirs+files):
            raise ValueError("source symlink is not copied")
    shutil.copytree(ROOT,target,ignore=shutil.ignore_patterns(*ignored))
    for rel in SOURCES:
        shutil.copy2(REVIEW/rel,target/rel)
    if any((target/p).exists() for p in prior.EXTRAS):
        raise ValueError("candidate scaffold unexpectedly contains external diagnostic helpers")
    dump(target / "s020-manifest.json",dict(project=str(target),**manifest))
    verify_project(target)
    return target


def verify_project(project):
    manifest=verify_review()
    for rel, expected in manifest["files"].items():
        if digest(normalized(project/rel)) != expected:
            raise ValueError("candidate project source changed: "+rel)
    return manifest


def preprocess_check(destination):
    output=require_destination(destination)
    output.mkdir(parents=True)
    source,_=original_sources()
    original=output/'original'
    for rel,text in source.items():
        path=original/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text,encoding='utf-8',newline='\n')
    stubs=output/'stubs'
    for rel in ('kernel_operator.h','kernel_tiling/kernel_tiling.h', 'ascendc/host_api/tiling/template_argument.h',
                'register/op_def_registry.h','op_common/log/log.h','op_common/op_host/util/math_util.h',
                'op_common/op_host/util/platform_util.h'):
        path=stubs/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('// Preprocessing stub only.\n')
    report={}
    for rel in (prior.KERNEL,prior.HOST):
        texts=[]
        for label,folder in (('original',original),('seven_files',REVIEW)):
            command=['g++','-std=c++17','-E','-P','-x','c++','-I'+os.path.relpath(stubs,ROOT),
                     os.path.relpath(folder/rel,ROOT)]
            proc=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,errors='replace')
            (output/(Path(rel).name+'.'+label+'.stderr.log')).write_text(proc.stderr,encoding='utf-8')
            if proc.returncode: raise RuntimeError(proc.stderr)
            # Ignore empty lines caused by include boundaries; retain all nonempty source text.
            canonical='\n'.join(line.rstrip() for line in proc.stdout.splitlines() if line.strip())
            texts.append(canonical)
        if texts[0]!=texts[1]:
            raise ValueError('preprocessed code differs: '+rel)
        report[rel]=dict(equal=True,sha256=digest(texts[0].encode()),characters=len(texts[0]))
    dump(output/'preprocess-equivalence.json',dict(status='HOST_PREPROCESSING_ONLY',device_executed=False,
        note='CANN includes stubbed only for local include-expansion equivalence; actual CANN build still required.',files=report))
    print(json.dumps(report,indent=2),flush=True)


def baseline_preflight(baseline):
    manifest=json.loads((baseline/'projects/manifest.json').read_text(encoding='utf-8'))
    _,expected_sources=original_sources()
    entry=manifest['variants'][POLICY]
    if entry['files']!=expected_sources:
        raise ValueError('S019 R baseline source manifest differs from tested evidence')
    # A moved baseline may still contain old absolute paths in its manifest.
    # Only R is needed; the F diagnostic project may have been cleaned separately.
    original_project=baseline/'projects'/POLICY
    for rel,expected in expected_sources.items():
        if digest(normalized(original_project/rel))!=expected:
            raise ValueError('S019 R source changed: '+rel)
    evidence=json.loads((baseline/'matrix/summary.json').read_text(encoding='utf-8'))
    if evidence['counts']!=dict(PASS=145,FAIL=0,ERROR=0,PROBE=12):
        raise ValueError('S019 baseline matrix evidence differs')
    probes=json.loads((baseline/'probes'/POLICY/'results.json').read_text(encoding='utf-8'))
    if len(probes)!=15: raise ValueError('S019 probe baseline is incomplete')
    for name,row in probes.items():
        if row['run']['status']!='EXECUTED' or set(row.get('output_hashes',{}))!=set(old.NAMES):
            raise ValueError('S019 probe did not execute: '+name)
        for output,expected in row['output_hashes'].items():
            if digest((baseline/'probes'/POLICY/'cases'/name/'output'/(output+'.bin')).read_bytes())!=expected:
                raise ValueError('saved S019 probe output changed: '+name+'/'+output)
    for name in old.NAMES:
        if not (baseline/'matrix/cases/large_f32_i32_c524289/output'/(name+'.bin')).is_file():
            raise FileNotFoundError('S019 large-C baseline output missing')
    return probes


def check(project,runner,output,baseline):
    verify_project(project)
    previous=baseline_preflight(baseline)
    env=prior.environment(project,output)
    jobs=[(c,d,baseline/'probes'/POLICY/'cases'/c['name'],previous[c['name']]['output_hashes'])
          for c,d in prior.cases(output)]
    index,large=old.select_cases(old.cases(),'large_f32_i32_c524289')[0]
    data=old.inputs_for(large,20261119+index)
    case=make_case(large['name'],dtype=large['dtype'],count_type=large['count_type'],c=large['c'],
                   counts=large['counts'],momentum=large['momentum'],eps=large['eps'])
    folder=baseline/'matrix/cases'/case['name']
    hashes={n:digest((folder/'output'/(n+'.bin')).read_bytes()) for n in old.NAMES}
    jobs.append((case,data,folder,hashes))
    results={}
    for case,data,base,hashes in jobs:
        require_input_identity(base,data)
        folder=output/'cases'/case['name']
        meta,values=run_one(case,data,folder,runner,env)
        row=dict(case=case,run=meta,baseline_output_hashes=hashes)
        if values is not None:
            if not Path(meta['library']).resolve().is_relative_to(project):
                raise ValueError('wrong candidate API library')
            row['output_hashes']=output_hashes(folder)
            row['byte_identical_to_S019_R']=row['output_hashes']==hashes
            row['vs_original_reference']=compare_all(values,old.golden(case,data))
        results[case['name']]=row
        dump(output/'results.json',results)
        print(case['name']+' '+json.dumps(dict(status=meta['status'],
             bytes_equal=row.get('byte_identical_to_S019_R'))),flush=True)
    errors=[n for n,r in results.items() if r['run']['status']!='EXECUTED' or r['run'].get('guards')!='OK']
    differences=[n for n,r in results.items() if not r.get('byte_identical_to_S019_R',False)]
    verify_project(project)
    summary=dict(status='PACKAGING_EQUIVALENCE_ONLY',cases=len(results),execution_or_guard_errors=errors,
        byte_differences=differences,all_sixteen_byte_identical=len(results)==16 and not errors and not differences,
        formal_baseline='140dbdf',platform_status='UNVERIFIED',policy=POLICY,
        limitations='S019 attribute collision remains; the package does not recover arbitrary Python values.')
    dump(output/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary['all_sixteen_byte_identical'] else 2


def main():
    parser=argparse.ArgumentParser()
    act=parser.add_mutually_exclusive_group(required=True)
    act.add_argument('--freeze',action='store_true')
    act.add_argument('--prepare',type=Path)
    act.add_argument('--preprocess',type=Path)
    act.add_argument('--preflight',type=Path)
    act.add_argument('--check',type=Path,help='built seven-file project')
    parser.add_argument('--runner',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--baseline',type=Path,default=ROOT/('samples/build/s019-'+RUN))
    args=parser.parse_args()
    if args.freeze: print(json.dumps(freeze(),indent=2));return 0
    if args.prepare: print(prepare(args.prepare));return 0
    if args.preprocess: preprocess_check(args.preprocess);return 0
    if args.preflight: baseline_preflight(args.preflight.resolve());print('S019 baseline verified.');return 0
    if not args.runner or not args.output: parser.error('--check requires --runner and --output')
    output=require_destination(args.output);output.mkdir(parents=True)
    return check(args.check.resolve(),args.runner.resolve(),output,args.baseline.resolve())


if __name__=='__main__': raise SystemExit(main())
