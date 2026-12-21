"""Senaryo S3: Gerçek zamanlı hız ölçümü (FPS ve gecikme).

Hoca şartı: CPU'da (GPU hızlandırması kapalı) >= 10 kare/s; işlemci, çözünürlük ve model
belirtilerek 5 dakikalık ölçüm; GPU sonucu ayrıca.

Kullanım:
    python scripts/benchmark.py --device cpu --duration 300                 # kamera ile, 5 dk
    python scripts/benchmark.py --device 0   --duration 300                 # aynı ölçüm GPU'da
    python scripts/benchmark.py --device cpu --source data/neu_det_yolo/images/test --duration 60

--device cpu verildiğinde GPU, torch yüklenmeden önce tamamen gizlenir.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visqc.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from visqc.detector import force_cpu_only  # noqa: E402

FPS_TARGET = 10.0


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", help="cpu ya da 0")
    ap.add_argument("--duration", type=float, default=300, help="Saniye (hoca şartı: 300)")
    ap.add_argument("--source", default=None, help="Kamera numarası, video ya da görüntü klasörü")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None, help="CPU iş parçacığı sayısı (varsayılan: torch)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-thread", action="store_true", help="Kamerayı sıralı oku (eski davranış, karşılaştırma için)")
    args = ap.parse_args()

    if args.device == "cpu":
        force_cpu_only()  # torch içeri aktarılmadan önce olmalı

    import torch

    from visqc.camera import FrameSource
    from visqc.detector import Detector
    from visqc.preprocess import Preprocessor, predict_frame
    from visqc.sysinfo import system_info

    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config(args.config)
    cam = cfg["camera"]
    mcfg = dict(cfg["model"], device=args.device)
    if args.imgsz:
        mcfg["imgsz"] = args.imgsz
    det = Detector.from_config(mcfg, weights=resolve_path(args.weights or mcfg["weights"]))
    pre = Preprocessor.from_config(cfg.get("preprocess"))
    width, height = args.width or cam["width"], args.height or cam["height"]
    source = args.source if args.source is not None else cam["source"]

    with FrameSource(source, width, height, threaded=not args.no_thread, crop=cam.get("crop")) as src:
        first = src.read()
        if first is None:
            print("HATA: kaynaktan kare okunamadı")
            return 1
        frame_res = f"{first.shape[1]}x{first.shape[0]}"
        print(f"Isınma... (model {det.model_name}, cihaz {args.device}, kare {frame_res})")
        for _ in range(5):
            predict_frame(det, pre, first)

        rows = []
        t_start = time.perf_counter()
        last_print = t_start
        while True:
            t0 = time.perf_counter()
            if t0 - t_start >= args.duration:
                break
            frame = src.read()
            t1 = time.perf_counter()
            if frame is None:
                break
            _, infer_ms, _ = predict_frame(det, pre, frame)  # ön işleme dahil
            t2 = time.perf_counter()
            rows.append(
                {
                    "t": round(t2 - t_start, 3),
                    "capture_ms": round((t1 - t0) * 1000, 2),
                    "infer_ms": round(infer_ms, 2),
                    "total_ms": round((t2 - t0) * 1000, 2),
                }
            )
            if t2 - last_print >= 10:
                print(f"  {t2 - t_start:5.0f} sn  {len(rows) / (t2 - t_start):5.1f} FPS")
                last_print = t2
        elapsed = time.perf_counter() - t_start
        threaded, dropped, backend, crop, cam_res = src.threaded, src.dropped, src.backend, src.crop, src.resolution

    infer = [r["infer_ms"] for r in rows]
    total = [r["total_ms"] for r in rows]
    fps = len(rows) / elapsed if elapsed else 0.0
    result = {
        "scenario": "S3_speed",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "model": det.model_name,
        "weights": det.weights,
        "imgsz": det.imgsz,
        "device": args.device,
        "source": str(source),
        "frame_resolution": frame_res,
        "camera_backend": backend,
        "preprocess": vars(pre),
        "camera_resolution": f"{cam_res[0]}x{cam_res[1]}" if cam_res else None,
        "camera_crop": list(crop) if crop else None,
        "camera_threaded": threaded,
        "camera_frames_dropped": dropped,
        "duration_s": round(elapsed, 1),
        "frames": len(rows),
        "fps_mean": round(fps, 2),
        "infer_ms": {
            "mean": round(statistics.mean(infer), 2),
            "p50": pct(infer, 50),
            "p95": pct(infer, 95),
            "max": max(infer),
        },
        "end_to_end_ms": {
            "mean": round(statistics.mean(total), 2),
            "p50": pct(total, 50),
            "p95": pct(total, 95),
            "max": max(total),
        },
        "target_fps_cpu": FPS_TARGET,
        "pass": fps >= FPS_TARGET if args.device == "cpu" else None,
        "system": system_info(args.device),
    }

    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    dev = "cpu" if args.device == "cpu" else f"gpu{args.device}"
    name = f"S3_speed_{dev}_{Path(det.weights).stem}_{det.imgsz}_{datetime.now():%Y%m%d_%H%M%S}"
    (reports / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(reports / f"{name}_frames.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    s = result["system"]
    print(f"\nİşlemci : {s['cpu']} ({s['logical_cores']} mantıksal çekirdek, torch {s.get('torch_threads')} iş parçacığı)")
    if s.get("gpu"):
        print(f"GPU     : {s['gpu']}")
    print(f"Model   : {det.model_name}   Kare: {frame_res}   Süre: {elapsed:.0f} sn   Kare sayısı: {len(rows)}")
    print(f"FPS     : {fps:.1f}" + (f"  (hedef ≥ {FPS_TARGET:.0f}: {'SAĞLANDI' if result['pass'] else 'SAĞLANMADI'})" if args.device == "cpu" else ""))
    if threaded:
        print(f"Kamera  : {backend}, ayrı iş parçacığında okundu; işlenmeden atlanan kare: {dropped}")
    print(f"Çıkarım : ort {result['infer_ms']['mean']} ms, p95 {result['infer_ms']['p95']} ms")
    print(f"Rapor   : {reports / (name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
