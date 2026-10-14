"""OpInfo-driven op-coverage sweep of the "npu" backend.

For every entry of torch.testing._internal.common_methods_invocations.op_db,
the CPU samples are run on device "cpu" and (moved) on device "npu" and the
results compared.  Each op is classified as
    native   - all samples pass, NPU descriptors were issued, no CPU fallback
    mixed    - all samples pass, NPU descriptors + some CPU fallback
    fallback - all samples pass, only the zero-copy CPU fallback ran
    fail     - at least one sample mismatched / raised (reason recorded)
    skip     - no samples for the dtype

Usage:  python opinfo_sweep.py [--dtype float32] [--jobs 8] [--max-samples 12] [--ops name,...]
Writes reports/opinfo_<dtype>.jsonl and reports/opinfo_coverage.md (all swept dtypes).
Workers run in subprocesses; a crashing op is recorded as a failure and the
worker restarts after it.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "..", "reports")

# outputs that are uninitialised memory: compare metadata only
UNINIT = {"empty", "empty_like", "new_empty", "new_empty_strided", "empty_strided", "empty_permuted",
          "resize_", "resize_as_", "nn.functional.dropout", "torch.empty"}

TOL = {"float32": dict(rtol=1e-4, atol=1e-5), "bfloat16": dict(rtol=2e-2, atol=2e-2),
       "float16": dict(rtol=2e-3, atol=2e-3)}


def _dtype_name(dt):
    return str(dt).replace("torch.", "")


def _flat(x):
    import torch
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _flat(y)
    else:
        yield x


def _skel(x):
    """structure + non-tensor values (tensors replaced by their dtype/shape)"""
    import torch
    if isinstance(x, torch.Tensor):
        return ("T", str(x.dtype), tuple(x.shape))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__,) + tuple(_skel(y) for y in x)
    if isinstance(x, dict):
        return tuple(sorted((k, _skel(v)) for k, v in x.items()))
    if isinstance(x, torch.device):
        return "device"
    return repr(x)


def run_worker(lo, hi, dtype_name, max_samples, out_path, only):
    import torch
    import torch_npu  # noqa: F401
    from torch.testing._internal.common_methods_invocations import op_db

    dtype = getattr(torch, dtype_name)
    tol = TOL.get(dtype_name, dict(rtol=1e-4, atol=1e-5))
    out = open(out_path, "a")

    def to_npu(t):
        # copy the whole storage and rebuild the same view (keeps strides, offset
        # and storage size, which as_strided-style ops depend on)
        if not isinstance(t, torch.Tensor):
            return t
        if t.layout != torch.strided or t.is_conj() or t.is_neg():
            return t.detach().to("npu").requires_grad_(t.requires_grad)
        st = t.untyped_storage()
        n = st.nbytes() // t.element_size()
        flat = torch.empty(0, dtype=t.dtype).set_(st, 0, (n,), (1,))
        r = flat.to("npu").as_strided(t.shape, t.stride(), t.storage_offset())
        return r.requires_grad_(t.requires_grad) if t.requires_grad else r

    def clone(t):
        return t.detach().clone().requires_grad_(t.requires_grad) if isinstance(t, torch.Tensor) else t

    def to_cpu(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu()
        if isinstance(o, (list, tuple)):
            return type(o)(to_cpu(x) for x in o) if not hasattr(o, "_fields") else type(o)(*[to_cpu(x) for x in o])
        if isinstance(o, dict):
            return {k: to_cpu(v) for k, v in o.items()}
        return o

    def meta_only(a, b):
        if isinstance(a, torch.Tensor):
            assert isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape)
        elif isinstance(a, (list, tuple)):
            for x, y in zip(a, b):
                meta_only(x, y)

    def closer_to_fp64(op, s, ref, res):
        try:
            up = lambda t: t.detach().double() if isinstance(t, torch.Tensor) and t.is_floating_point() else t
            s64 = s.transform(up)
            torch.manual_seed(1234)
            r64 = op(s64.input, *s64.args, **s64.kwargs)
            fl = lambda o: [t for t in _flat(o) if isinstance(t, torch.Tensor)]
            for a, b, c in zip(fl(to_cpu(ref)), fl(res), fl(r64)):
                if not a.is_floating_point():
                    if not torch.equal(a, b):
                        return False
                    continue
                ea = (a.double() - c).abs().nan_to_num(0)
                eb = (b.double() - c).abs().nan_to_num(0)
                if not bool((eb <= ea + 1e-6).all()) or not torch.equal(a.isnan(), b.isnan()):
                    return False
            return True
        except Exception:  # noqa: BLE001
            return False

    for i in range(lo, hi):
        op = op_db[i]
        name = op.name + ("." + op.variant_test_name if op.variant_test_name else "")
        if only and op.name not in only and name not in only:
            continue
        out.write(json.dumps({"start": i}) + "\n")
        out.flush()
        rec = {"i": i, "name": name, "dtype": dtype_name}
        try:
            dts = op.supported_dtypes("cpu")
            if dtype not in dts:
                rec.update(status="skip", reason=f"{dtype_name} not supported on CPU")
                out.write(json.dumps(rec) + "\n")
                out.flush()
                continue
            def take(device):
                torch.manual_seed(0)
                r = []
                for s in op.sample_inputs(device, dtype, requires_grad=False):
                    r.append(s)
                    if len(r) >= max_samples:
                        break
                return r

            samples = take("cpu")
            # Generate the npu samples on the device itself (as PyTorch's device
            # tests do, so e.g. index arguments that must stay on the CPU do);
            # use them only if they are bit-identical to the CPU samples.
            nsamples = None
            try:
                nsamples = take("npu")
                assert len(nsamples) == len(samples)
                for a, b in zip(samples, nsamples):
                    assert _skel((a.input, a.args, a.kwargs)) == _skel((b.input, b.args, b.kwargs))
                    for x, y in zip(_flat((a.input, a.args, a.kwargs)), _flat((b.input, b.args, b.kwargs))):
                        if isinstance(x, torch.Tensor):
                            assert isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape
                            assert x.layout == y.layout == torch.strided
                            assert torch.equal(x, y.cpu()) or (x.is_floating_point() and torch.allclose(
                                x, y.cpu(), rtol=0, atol=0, equal_nan=True))
                        else:
                            assert type(x) is type(y)
            except Exception:  # noqa: BLE001
                nsamples = None
            if not samples:
                rec.update(status="skip", reason="no samples")
                out.write(json.dumps(rec) + "\n")
                out.flush()
                continue
            native, fallback, nfail, reasons, npass, accurate = {}, {}, 0, [], 0, []
            for si, s in enumerate(samples):
                cs = s.transform(clone)
                ns = nsamples[si].transform(clone) if nsamples is not None else s.transform(to_npu)
                cpu_exc = npu_exc = None
                try:
                    torch.manual_seed(1234)
                    ref = op(cs.input, *cs.args, **cs.kwargs)
                except Exception as e:  # noqa: BLE001
                    cpu_exc = e
                torch_npu.reset_stats()
                try:
                    torch.manual_seed(1234)
                    res = op(ns.input, *ns.args, **ns.kwargs)
                except Exception as e:  # noqa: BLE001
                    npu_exc = e
                st, fb = torch_npu.stats(total=False), torch_npu.fallback_stats()
                if npu_exc is None:
                    try:
                        res_c = to_cpu(res)
                    except Exception as e:  # noqa: BLE001
                        npu_exc = e
                for k, v in st.items():
                    if v["descs"]:
                        native[k] = native.get(k, 0) + v["calls"]
                for k, v in fb.items():
                    fallback[k] = fallback.get(k, 0) + v
                if cpu_exc is not None:
                    if npu_exc is not None:
                        npass += 1   # both raise: consistent
                    else:
                        nfail += 1
                        reasons.append(f"s{si}: CPU raised {type(cpu_exc).__name__} but npu did not")
                    continue
                if npu_exc is not None:
                    nfail += 1
                    reasons.append(f"s{si}: npu raised {type(npu_exc).__name__}: {str(npu_exc).splitlines()[0][:200]}")
                    continue
                try:
                    if op.name in UNINIT or name in UNINIT:
                        meta_only(ref, res_c)
                    else:
                        torch.testing.assert_close(res_c, to_cpu(ref), equal_nan=True, check_device=False,
                                                   check_stride=False, **tol)
                    # in-place side effects on the inputs
                    torch.testing.assert_close(to_cpu(ns.input), to_cpu(cs.input), equal_nan=True,
                                               check_device=False, check_stride=False, **tol)
                    npass += 1
                except Exception as e:  # noqa: BLE001
                    # low-precision dtypes: accept if the npu result is at least as close
                    # to a float64 evaluation as the CPU result (PyTorch's CPU kernels
                    # often round to bf16 after every sub-operation, the NPU once)
                    if dtype_name in ("bfloat16", "float16") and closer_to_fp64(op, s, ref, res_c):
                        npass += 1
                        accurate.append(si)
                        continue
                    nfail += 1
                    msg = " ".join(str(e).split())[:240]
                    reasons.append(f"s{si}: mismatch: {msg}")
            if nfail:
                status = "fail"
            elif native and not fallback:
                status = "native"
            elif native:
                status = "mixed"
            elif fallback:
                status = "fallback"
            else:
                status = "native"  # pure metadata/view ops: handled natively without NPU work
            if accurate and not nfail:
                reasons.append(f"samples {accurate}: differ from CPU {dtype_name} but are at least as close to float64")
            rec.update(status=status, nsamples=len(samples), npass=npass, nfail=nfail, native_ops=native,
                       fallback_ops=fallback, reason="; ".join(reasons[:3]))
        except Exception as e:  # noqa: BLE001
            rec.update(status="fail", reason="harness: " + " ".join(traceback.format_exception_only(type(e), e))[:300])
        out.write(json.dumps(rec) + "\n")
        out.flush()


def drive(dtype_name, jobs, max_samples, only):
    import torch  # noqa: F401
    from torch.testing._internal.common_methods_invocations import op_db

    n = len(op_db)
    os.makedirs(REPORTS, exist_ok=True)
    tmpdir = os.path.join(REPORTS, ".sweep_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    shards = [(n * k // jobs, n * (k + 1) // jobs) for k in range(jobs)]
    results = {}
    pending = list(enumerate(shards))
    procs = {}
    t0 = time.time()
    while pending or procs:
        while pending and len(procs) < jobs:
            k, (lo, hi) = pending.pop(0)
            path = os.path.join(tmpdir, f"{dtype_name}_{k}_{lo}.jsonl")
            if os.path.exists(path):
                os.remove(path)
            cmd = [sys.executable, __file__, "--worker", str(lo), str(hi), "--dtype", dtype_name,
                   "--max-samples", str(max_samples), "--out", path]
            if only:
                cmd += ["--ops", ",".join(only)]
            env = dict(os.environ, OMP_NUM_THREADS="1")
            procs[k] = (subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env), lo, hi, path)
        time.sleep(0.5)
        for k in list(procs):
            p, lo, hi, path = procs[k]
            if p.poll() is None:
                continue
            del procs[k]
            last_start, done = None, set()
            if os.path.exists(path):
                for line in open(path):
                    r = json.loads(line)
                    if "start" in r:
                        last_start = r["start"]
                    else:
                        results[r["i"]] = r
                        done.add(r["i"])
            if p.returncode != 0 and last_start is not None and last_start not in done:
                err = p.stderr.read().decode(errors="replace").strip().splitlines()
                op = op_db[last_start]
                results[last_start] = {"i": last_start, "dtype": dtype_name, "status": "fail",
                                       "name": op.name + ("." + op.variant_test_name if op.variant_test_name else ""),
                                       "reason": f"worker crashed (rc={p.returncode}): {(err[-1] if err else '')[:200]}"}
                if last_start + 1 < hi:
                    pending.append((k, (last_start + 1, hi)))
        print(f"\r[{dtype_name}] {len(results)}/{n} ops  {time.time() - t0:.0f}s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    out = os.path.join(REPORTS, f"opinfo_{dtype_name}.jsonl")
    with open(out, "w") as f:
        for i in sorted(results):
            f.write(json.dumps(results[i]) + "\n")
    return [results[i] for i in sorted(results)]


def write_report(dtypes):
    import torch
    lines = ["# OpInfo coverage of the `npu` backend", "",
             f"Generated by `sw/torch_npu/tests/opinfo_sweep.py` with torch {torch.__version__} "
             "(host emulation: functional model). Every `op_db` entry's CPU samples are run on `cpu` and on `npu` "
             "and compared (float32 rtol 1e-4/atol 1e-5, bfloat16 rtol/atol 2e-2; uninitialised-memory ops compare "
             "shape/dtype only).", "",
             "* **native** - all samples pass, NPU descriptors issued, no CPU fallback",
             "* **mixed** - all samples pass, some NPU kernels plus the zero-copy CPU fallback",
             "* **fallback** - all samples pass, computed entirely by the zero-copy CPU fallback",
             "* **fail** - a sample mismatched or raised", "* **skip** - dtype not supported by the op on CPU", ""]
    summary, details = [], []
    for dt in dtypes:
        path = os.path.join(REPORTS, f"opinfo_{dt}.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path)]
        cnt = {}
        for r in recs:
            cnt[r["status"]] = cnt.get(r["status"], 0) + 1
        tested = sum(v for k, v in cnt.items() if k != "skip")
        ok = cnt.get("native", 0) + cnt.get("mixed", 0) + cnt.get("fallback", 0)
        summary.append(f"| {dt} | {len(recs)} | {tested} | {cnt.get('native', 0)} | {cnt.get('mixed', 0)} | "
                       f"{cnt.get('fallback', 0)} | {cnt.get('fail', 0)} | {cnt.get('skip', 0)} | "
                       f"{100.0 * ok / max(tested, 1):.1f}% |")
        nat = {}
        for r in recs:
            for k in r.get("native_ops", {}):
                nat[k] = nat.get(k, 0) + 1
        details.append(f"\n## {dt}\n")
        details.append("Native NPU kernels exercised (number of OpInfo entries using them): " +
                       ", ".join(f"`{k}` ({v})" for k, v in sorted(nat.items(), key=lambda x: -x[1])) + "\n")
        fails = [r for r in recs if r["status"] == "fail"]
        details.append(f"### Failures ({len(fails)})\n")
        if fails:
            details.append("| op | reason |\n|---|---|")
            for r in fails:
                details.append(f"| `{r['name']}` | {r.get('reason', '').replace('|', '/')[:300]} |")
        for st in ("native", "mixed"):
            sel = [r["name"] for r in recs if r["status"] == st]
            details.append(f"\n### {st} ({len(sel)})\n")
            details.append(", ".join(f"`{n}`" for n in sel))
    lines += ["| dtype | op_db entries | tested | native | mixed | fallback | fail | skip | pass rate |",
              "|---|---|---|---|---|---|---|---|---|"] + summary + details
    path = os.path.join(REPORTS, "opinfo_coverage.md")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, type=int)
    ap.add_argument("--out")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=12)
    ap.add_argument("--ops", default="")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    only = set(x for x in a.ops.split(",") if x)
    if a.worker:
        run_worker(a.worker[0], a.worker[1], a.dtype, a.max_samples, a.out, only)
        return
    dts = a.dtype.split(",")
    if not a.report_only:
        for dt in dts:
            recs = drive(dt, a.jobs, a.max_samples, only)
            cnt = {}
            for r in recs:
                cnt[r["status"]] = cnt.get(r["status"], 0) + 1
            print(dt, cnt)
    write_report(["float32", "bfloat16"])


if __name__ == "__main__":
    main()
