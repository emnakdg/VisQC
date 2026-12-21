"""Canlı muayene: kamera -> YOLO -> parça bazlı KABUL/RED -> SQLite kaydı.

Kullanım:
    python app/live_inspection.py                       # otomatik parça algılama
    python app/live_inspection.py --manual              # her parça için BOŞLUK tuşu
    python app/live_inspection.py --source data/neu_det_yolo/images/test --manual   # kamerasız deneme

Tuşlar:
    BOŞLUK  parçayı elle muayene et
    b       boş sahneyi arka plan olarak kaydet (otomatik modda kamera önü boşken basın)
    q       çık
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from visqc.camera import FrameSource  # noqa: E402
from visqc.classes import TR_NAMES  # noqa: E402
from visqc.config import load_config, resolve_path  # noqa: E402
from visqc.decision import NOK, aggregate_part  # noqa: E402
from visqc.detector import Detector, draw_detections, draw_verdict  # noqa: E402
from visqc.preprocess import Preprocessor, predict_frame  # noqa: E402
from visqc.presence import PRESENT, PartPresenceTracker  # noqa: E402
from visqc.storage import InspectionStore  # noqa: E402

WINDOW = "VisQC - canli muayene"
VERDICT_SHOW_S = 3.0  # elle modda sonucun ekranda kalma süresi


def ascii_tr(text: str) -> str:
    return text.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--manual", action="store_true", help="Otomatik parça algılamayı kapat")
    ap.add_argument("--lighting", default="", help="Kayıtlara yazılacak aydınlatma etiketi")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["model"]["device"] = args.device
    cam, dcfg, scfg = cfg["camera"], cfg["decision"], cfg["storage"]

    det = Detector.from_config(cfg["model"], weights=resolve_path(args.weights or cfg["model"]["weights"]))
    store = InspectionStore(resolve_path(scfg["db_path"]))
    image_dir = resolve_path(scfg["image_dir"])
    image_dir.mkdir(parents=True, exist_ok=True)
    tracker = PartPresenceTracker.from_config(cfg["presence"])
    pre = Preprocessor.from_config(cfg.get("preprocess"))
    source = args.source if args.source is not None else cam["source"]

    collecting = False
    buf_dets: list = []
    buf_frames: list = []
    buf_ms: list = []
    last = None  # (insp_id, PartResult, zaman)
    frame_times: deque = deque(maxlen=30)

    with FrameSource(source, cam["width"], cam["height"], crop=cam.get("crop")) as src:
        print(f"Kaynak: {source} ({src.kind})  Model: {det.model_name}  Cihaz: {det.device}")
        print("Mod:", "ELLE (BOŞLUK)" if args.manual else "OTOMATİK (önce boş sahnede 'b')")
        while True:
            frame = src.read()
            if frame is None:
                print("Kaynak bitti.")
                break
            dets, ms, card_found = predict_frame(det, pre, frame)
            frame_times.append(time.perf_counter())

            event = None if args.manual else tracker.update(frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                tracker.set_background(frame)
                print("Arka plan kaydedildi.")
            if not collecting and (event == "part_ready" or (args.manual and key == ord(" "))):
                collecting, buf_dets, buf_frames, buf_ms = True, [], [], []

            if collecting:
                buf_dets.append(dets)
                buf_frames.append(frame)
                buf_ms.append(ms)
                if len(buf_dets) >= dcfg["frames_per_part"]:
                    result = aggregate_part(buf_dets, dcfg["defect_conf"], dcfg["min_defect_frames"])
                    insp_id = store.add(
                        result,
                        source=str(source),
                        lighting=args.lighting or None,
                        model=det.model_name,
                        latency_ms=round(sum(buf_ms) / len(buf_ms), 2),
                        note="manual" if args.manual else "auto",
                    )
                    best = buf_frames[result.best_frame_index]
                    shot = draw_detections(best, buf_dets[result.best_frame_index], dcfg["defect_conf"])
                    img_path = image_dir / f"{insp_id}.jpg"
                    cv2.imwrite(str(img_path), shot)
                    store.set_image_path(insp_id, str(img_path))
                    last = (insp_id, result, time.time())
                    collecting = False
                    kinds = ", ".join(TR_NAMES.get(k, k) for k in result.defects) or "-"
                    print(f"{insp_id}: {result.verdict}  hatalar: {kinds}  ({result.n_defect_frames}/{result.n_frames} kare)")

            view = draw_detections(frame, dets, dcfg["defect_conf"])
            show_last = last is not None and (
                (not args.manual and tracker.state == PRESENT and not collecting)
                or (args.manual and time.time() - last[2] < VERDICT_SHOW_S)
            )
            if collecting:
                view = cv2.rectangle(view, (0, 0), (view.shape[1], 40), (120, 120, 120), -1)
                cv2.putText(view, f"Muayene ediliyor... {len(buf_dets)}/{dcfg['frames_per_part']}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            elif show_last:
                insp_id, result, _ = last
                kinds = ", ".join(TR_NAMES.get(k, k) for k in result.defects)
                view = draw_verdict(view, result.verdict, ascii_tr(f"{insp_id}  {kinds}" if result.verdict == NOK else insp_id))

            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0
            state = "ELLE" if args.manual else f"{tracker.state} degisim:{tracker.last_changed_ratio:.3f}"
            card = "" if card_found is None else (" | kart: var" if card_found else " | KART YOK")
            info = f"FPS {fps:4.1f} | cikarim {ms:5.1f} ms | {state}{card} | kayit: {store.count()}"
            cv2.putText(view, info, (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
