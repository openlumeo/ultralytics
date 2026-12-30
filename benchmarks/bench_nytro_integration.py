#!/usr/bin/env python3
"""End-to-End & Seam-Level Paired A/B Benchmark for openlumeo/ultralytics + Nytro.

Toggles ``ULTRALYTICS_USE_NYTRO=0`` (stock Ultralytics) vs ``ULTRALYTICS_USE_NYTRO=1``
(Ultralytics + Nytro AOT-verified kernels) on the EXACT same repository checkout and hardware.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import tracemalloc

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def paired_ab(name: str, fn_stock, fn_nytro, rounds: int = 30, inner: int = 3, sync_cuda: bool = False):
    import torch

    def _run(fn, use_nytro: bool):
        os.environ["ULTRALYTICS_USE_NYTRO"] = "1" if use_nytro else "0"
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            fn()
        if sync_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter_ns() - t0) / 1e3 / inner

    # Warmup
    for _ in range(3):
        _run(fn_stock, False)
        _run(fn_nytro, True)

    # Peak Python heap
    gc.collect()
    os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
    tracemalloc.start()
    fn_stock()
    _, peak_s = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gc.collect()
    os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
    tracemalloc.start()
    fn_nytro()
    _, peak_n = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ts, tn, ratios = [], [], []
    for r in range(rounds):
        if r % 2 == 0:
            ds = _run(fn_stock, False)
            dn = _run(fn_nytro, True)
        else:
            dn = _run(fn_nytro, True)
            ds = _run(fn_stock, False)
        ts.append(ds)
        tn.append(dn)
        ratios.append(ds / dn)

    ps = statistics.median(ts)
    pn = statistics.median(tn)
    p95_n = sorted(tn)[int(0.95 * (rounds - 1))]
    rng = np.random.default_rng(2026)
    boots = sorted(float(np.median(rng.choice(ratios, size=rounds, replace=True))) for _ in range(2000))
    ci = [round(boots[50], 2), round(boots[1950], 2)]
    row = {
        "name": name,
        "stock_p50_us": round(ps, 2),
        "nytro_p50_us": round(pn, 2),
        "nytro_p95_us": round(p95_n, 2),
        "speedup": round(ps / pn, 2),
        "ci95": ci,
        "peak_stock_kb": round(peak_s / 1024.0, 1),
        "peak_nytro_kb": round(peak_n / 1024.0, 1),
    }
    print(
        f"{name:58s} | stock={row['stock_p50_us']:9.2f} us | nytro={row['nytro_p50_us']:8.2f} us | "
        f"x={row['speedup']:6.2f}x [{ci[0]:5.2f}, {ci[1]:5.2f}] | heap={row['peak_stock_kb']:7.1f} -> {row['peak_nytro_kb']:6.1f} KB"
    )
    return row


def run_suite(run_e2e_models: bool = False, out_path: str | None = None) -> dict:
    import cv2
    import nytro
    import PIL
    import torch
    import torchvision

    from ultralytics.data.augment import RandomHSV
    from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH
    from ultralytics.utils.nms import TorchNMS, nms_boxes
    from ultralytics.utils.ops import linear_sum_assignment

    try:
        import scipy

        scipy_ver = scipy.__version__
    except ImportError:
        scipy_ver = "not_installed"

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "none"
    print(
        f"ENV: os={platform.platform()} cpu={platform.processor() or platform.machine()} "
        f"cores={os.cpu_count()} gpu={gpu_name} py={platform.python_version()} "
        f"nytro={nytro.__version__} torch={torch.__version__} tv={torchvision.__version__} "
        f"cv2={cv2.__version__} pil={PIL.__version__} scipy={scipy_ver}"
    )

    rng = np.random.default_rng(2026)
    parity = {}
    rows = []

    # 1. NMS xyxy CPU (N=128 & N=1000)
    def make_boxes(n):
        x1 = rng.uniform(0, 500, n).astype(np.float32)
        y1 = rng.uniform(0, 500, n).astype(np.float32)
        x2 = x1 + rng.uniform(10, 120, n).astype(np.float32)
        y2 = y1 + rng.uniform(10, 120, n).astype(np.float32)
        b = torch.from_numpy(np.stack([x1, y1, x2, y2], axis=1))
        s = torch.from_numpy(rng.uniform(0.1, 0.99, n).astype(np.float32))
        return b, s

    b128, s128 = make_boxes(128)
    b1k, s1k = make_boxes(1000)
    os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
    k128_s = nms_boxes(b128, s128, 0.45)
    k1k_s = nms_boxes(b1k, s1k, 0.45)
    os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
    k128_n = nms_boxes(b128, s128, 0.45)
    k1k_n = nms_boxes(b1k, s1k, 0.45)
    parity["nms_cpu_128_exact"] = bool(torch.equal(k128_s, k128_n))
    parity["nms_cpu_1000_exact"] = bool(torch.equal(k1k_s, k1k_n))
    assert parity["nms_cpu_128_exact"] and parity["nms_cpu_1000_exact"]

    rows.append(paired_ab("CPU nms_boxes xyxy (N=128, vs TorchNMS host)", lambda: nms_boxes(b128, s128, 0.45), lambda: nms_boxes(b128, s128, 0.45), inner=5))
    rows.append(paired_ab("CPU nms_boxes xyxy (N=1000, vs torchvision CPU)", lambda: nms_boxes(b1k, s1k, 0.45), lambda: nms_boxes(b1k, s1k, 0.45), inner=3))

    # 2. OBB ProbIoU NMS (N=256) CPU & CUDA
    obbs = torch.from_numpy(
        np.column_stack([
            rng.uniform(20, 620, 256),
            rng.uniform(20, 620, 256),
            rng.uniform(10, 80, 256),
            rng.uniform(10, 80, 256),
            rng.uniform(-np.pi / 2, np.pi / 2, 256),
        ]).astype(np.float32)
    )
    sc_obb = torch.from_numpy(rng.uniform(0.1, 0.99, 256).astype(np.float32))
    os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
    obb_s = nms_boxes(obbs, sc_obb, 0.45, rotated=True)
    os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
    obb_n = nms_boxes(obbs, sc_obb, 0.45, rotated=True)
    # Note: fast_nms (parallel) vs greedy ProbIoU can keep slightly different counts on chained overlaps; record exact kept count
    parity["obb_256_kept_stock_vs_nytro"] = [int(len(obb_s)), int(len(obb_n))]
    rows.append(paired_ab("CPU nms_boxes OBB ProbIoU (N=256)", lambda: nms_boxes(obbs, sc_obb, 0.45, rotated=True), lambda: nms_boxes(obbs, sc_obb, 0.45, rotated=True), inner=3))

    if has_cuda:
        b128_g, s128_g = b128.cuda(), s128.cuda()
        b1k_g, s1k_g = b1k.cuda(), s1k.cuda()
        obbs_g, sc_obb_g = obbs.cuda(), sc_obb.cuda()
        os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
        k128g_s = nms_boxes(b128_g, s128_g, 0.45)
        k1kg_s = nms_boxes(b1k_g, s1k_g, 0.45)
        os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
        k128g_n = nms_boxes(b128_g, s128_g, 0.45)
        k1kg_n = nms_boxes(b1k_g, s1k_g, 0.45)
        parity["nms_cuda_128_exact"] = bool(torch.equal(k128g_s.cpu(), k128g_n.cpu()))
        parity["nms_cuda_1000_exact"] = bool(torch.equal(k1kg_s.cpu(), k1kg_n.cpu()))
        assert parity["nms_cuda_128_exact"] and parity["nms_cuda_1000_exact"]
        rows.append(paired_ab("CUDA nms_boxes xyxy (N=128)", lambda: nms_boxes(b128_g, s128_g, 0.45), lambda: nms_boxes(b128_g, s128_g, 0.45), inner=5, sync_cuda=True))
        rows.append(paired_ab("CUDA nms_boxes xyxy (N=1000, stays torchvision CUDA)", lambda: nms_boxes(b1k_g, s1k_g, 0.45), lambda: nms_boxes(b1k_g, s1k_g, 0.45), inner=5, sync_cuda=True))
        rows.append(paired_ab("CUDA nms_boxes OBB ProbIoU (N=256)", lambda: nms_boxes(obbs_g, sc_obb_g, 0.45, rotated=True), lambda: nms_boxes(obbs_g, sc_obb_g, 0.45, rotated=True), inner=3, sync_cuda=True))

    # 3. Tracker: Hungarian 64x64 + KalmanFilterXYAH (128 tracks)
    cost = rng.uniform(0.0, 100.0, (64, 64)).astype(np.float64)
    os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
    r_s, c_s = linear_sum_assignment(cost)
    os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
    r_n, c_n = linear_sum_assignment(cost)
    parity["lsa_64x64_cost_diff"] = float(abs(cost[r_s, c_s].sum() - cost[r_n, c_n].sum()))
    assert parity["lsa_64x64_cost_diff"] < 1e-10
    rows.append(paired_ab(f"linear_sum_assignment 64x64 (vs scipy={scipy_ver})", lambda: linear_sum_assignment(cost), lambda: linear_sum_assignment(cost), inner=10))

    kf = KalmanFilterXYAH()
    means = rng.uniform(10.0, 400.0, (128, 8)).astype(np.float64)
    covs = np.broadcast_to(np.eye(8, dtype=np.float64) * 10.0, (128, 8, 8)).copy()
    meas = means[:, :4] + rng.normal(0.0, 1.0, (128, 4))
    os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
    pm_s, pc_s = kf.multi_predict(means, covs)
    um_s, uc_s = kf.multi_update(pm_s, pc_s, meas)
    os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
    pm_n, pc_n = kf.multi_predict(means, covs)
    um_n, uc_n = kf.multi_update(pm_n, pc_n, meas)
    parity["kalman_predict_max_err"] = float(max(np.max(np.abs(pm_s - pm_n)), np.max(np.abs(pc_s - pc_n))))
    parity["kalman_update_max_err"] = float(max(np.max(np.abs(um_s - um_n)), np.max(np.abs(uc_s - uc_n))))
    assert parity["kalman_predict_max_err"] < 1e-10 and parity["kalman_update_max_err"] < 1e-10
    rows.append(paired_ab("KalmanFilterXYAH.multi_predict (128 tracks)", lambda: kf.multi_predict(means, covs), lambda: kf.multi_predict(means, covs), inner=5))
    rows.append(paired_ab("KalmanFilterXYAH.multi_update (128 tracks)", lambda: kf.multi_update(pm_s, pc_s, meas), lambda: kf.multi_update(pm_s, pc_s, meas), inner=3))

    # 4. RandomHSV 640x640
    img640 = rng.integers(0, 256, (640, 640, 3), dtype=np.uint8)
    hsv = RandomHSV(hgain=0.015, sgain=0.7, vgain=0.4)
    buf_hsv = img640.copy()
    def run_hsv():
        np.copyto(buf_hsv, img640)
        hsv.apply_image({"img": buf_hsv})
    rows.append(paired_ab("RandomHSV.apply_image 640x640 (vs OpenCV 3-pass)", run_hsv, run_hsv, inner=3))

    # 5. Real End-to-End YOLO Models (Detect, Classify, OBB) on CPU & GPU!
    e2e_rows = []
    if run_e2e_models:
        from ultralytics import YOLO

        frame1080 = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        batch16_640 = [rng.integers(0, 256, (640, 640, 3), dtype=np.uint8) for _ in range(16)]

        # Detect (yolo11n.pt) CPU + GPU
        det_m = YOLO("yolo11n.pt")
        # Warmup & check BasePredictor.preprocess parity directly
        det_m.predict([frame1080], device="cpu", verbose=False)
        pred_cpu = det_m.predictor
        os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
        t_s = pred_cpu.preprocess([frame1080])
        os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
        t_n = pred_cpu.preprocess([frame1080])
        parity["predictor_cpu_preprocess_max_diff"] = float((t_s - t_n).abs().max().item())
        rows.append(paired_ab("BasePredictor.preprocess CPU 1080p->640", lambda: pred_cpu.preprocess([frame1080]), lambda: pred_cpu.preprocess([frame1080]), inner=5))

        e2e_rows.append(paired_ab("E2E YOLO11n-det predict CPU (1080p, 1 frame)", lambda: det_m.predict([frame1080], device="cpu", verbose=False), lambda: det_m.predict([frame1080], device="cpu", verbose=False), rounds=14, inner=1))
        if has_cuda:
            det_m.predict([frame1080], device=0, verbose=False)
            e2e_rows.append(paired_ab("E2E YOLO11n-det predict CUDA L4 (1080p, 1 frame)", lambda: det_m.predict([frame1080], device=0, verbose=False), lambda: det_m.predict([frame1080], device=0, verbose=False), rounds=20, inner=1, sync_cuda=True))

        # Real photo (assets/bus.jpg) E2E detect parity + timing
        bus_img = cv2.imread(str(REPO / "ultralytics" / "assets" / "bus.jpg"))
        if bus_img is not None:
            os.environ["ULTRALYTICS_USE_NYTRO"] = "0"
            r_bus_s = det_m.predict([bus_img], device="cpu", verbose=False)[0]
            os.environ["ULTRALYTICS_USE_NYTRO"] = "1"
            r_bus_n = det_m.predict([bus_img], device="cpu", verbose=False)[0]
            parity["e2e_bus_det_boxes_count_stock_vs_nytro"] = [int(len(r_bus_s.boxes)), int(len(r_bus_n.boxes))]
            parity["e2e_bus_det_classes_exact"] = bool(torch.equal(r_bus_s.boxes.cls, r_bus_n.boxes.cls))
            if len(r_bus_s.boxes) == len(r_bus_n.boxes) and len(r_bus_s.boxes) > 0:
                parity["e2e_bus_det_xyxy_max_px_diff"] = float((r_bus_s.boxes.xyxy - r_bus_n.boxes.xyxy).abs().max().item())

        # Classify (yolo11n-cls.pt) CPU + GPU (batch=16 640->224)
        cls_m = YOLO("yolo11n-cls.pt")
        cls_m.predict(batch16_640, device="cpu", verbose=False)
        cls_pred = cls_m.predictor
        rows.append(paired_ab("ClassificationPredictor.preprocess CPU (B=16, 640->224)", lambda: cls_pred.preprocess(batch16_640), lambda: cls_pred.preprocess(batch16_640), rounds=20, inner=1))
        e2e_rows.append(paired_ab("E2E YOLO11n-cls predict CPU (B=16, 640->224)", lambda: cls_m.predict(batch16_640, device="cpu", verbose=False), lambda: cls_m.predict(batch16_640, device="cpu", verbose=False), rounds=14, inner=1))
        if has_cuda:
            cls_m.predict(batch16_640, device=0, verbose=False)
            cls_pred_g = cls_m.predictor
            rows.append(paired_ab("ClassificationPredictor.preprocess CUDA (B=16, 640->224)", lambda: cls_pred_g.preprocess(batch16_640), lambda: cls_pred_g.preprocess(batch16_640), rounds=20, inner=1, sync_cuda=True))
            e2e_rows.append(paired_ab("E2E YOLO11n-cls predict CUDA L4 (B=16, 640->224)", lambda: cls_m.predict(batch16_640, device=0, verbose=False), lambda: cls_m.predict(batch16_640, device=0, verbose=False), rounds=20, inner=1, sync_cuda=True))

        # OBB (yolo11n-obb.pt) CPU + GPU
        obb_m = YOLO("yolo11n-obb.pt")
        obb_m.predict([frame1080], device="cpu", verbose=False)
        e2e_rows.append(paired_ab("E2E YOLO11n-obb predict CPU (1080p, 1 frame)", lambda: obb_m.predict([frame1080], device="cpu", verbose=False), lambda: obb_m.predict([frame1080], device="cpu", verbose=False), rounds=14, inner=1))
        if has_cuda:
            obb_m.predict([frame1080], device=0, verbose=False)
            e2e_rows.append(paired_ab("E2E YOLO11n-obb predict CUDA L4 (1080p, 1 frame)", lambda: obb_m.predict([frame1080], device=0, verbose=False), lambda: obb_m.predict([frame1080], device=0, verbose=False), rounds=20, inner=1, sync_cuda=True))

    receipt = {
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "gpu": gpu_name,
            "cuda_available": has_cuda,
        },
        "versions": {
            "python": platform.python_version(),
            "nytro": nytro.__version__,
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "PIL": PIL.__version__,
            "scipy": scipy_ver,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
        "parity": parity,
        "seam_benchmarks": rows,
        "e2e_benchmarks": e2e_rows,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Saved receipt -> {out_path}")
    else:
        print("=== RECEIPT_JSON ===")
        print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", action="store_true", help="Run real YOLO11n-det/cls/obb end-to-end model benchmarks")
    ap.add_argument("--out", default=None, help="Output JSON receipt path")
    args = ap.parse_args()
    run_suite(run_e2e_models=args.e2e, out_path=args.out)
