from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import os
import re
from datetime import datetime

import numpy as np
from insightface.app import FaceAnalysis
import cv2
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.drawing.image import Image as XLImage


ROOT = Path(__file__).resolve().parent
PEOPLE_DIR = ROOT / "data" / "people"
TARGET_DIR = ROOT / "NeedToIndex"
OUTPUT_DIR = ROOT / "txt"
OUTPUT_FILE = OUTPUT_DIR / "needtoindex_recognition_results.txt"
ANNOTATED_DIR = ROOT / "NeedToIndex_Annotated"
UNKNOWN_CROP_DIR = ROOT / "UnknownFaceCrops"
UNKNOWN_EXCEL_FILE = OUTPUT_DIR / "unknown_faces_registry.xlsx"
RUN_LOG_FILE = OUTPUT_DIR / "run_log_unknown_excel.txt"

# Cosine threshold for accepting a face as one of labeled people.
# Raise this value if you see false positives; lower it if too many misses.
MATCH_THRESHOLD = 0.45
MIN_DET_SCORE = 0.60
MIN_FACE_SIDE = 45
UNKNOWN_REUSE_THRESHOLD = 0.62
UNKNOWN_ID_PREFIX = "U"
UNKNOWN_ID_START = 1


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def add_nvidia_runtime_bins_to_path() -> None:
    """Ensure CUDA/cuDNN DLLs from pip NVIDIA packages are visible on Windows."""
    site_packages = Path(__file__).resolve().parent / ".venv" / "Lib" / "site-packages"
    nvidia_root = site_packages / "nvidia"
    if not nvidia_root.exists():
        return

    bin_dirs = [p for p in nvidia_root.glob("**/bin") if p.is_dir()]
    if not bin_dirs:
        return

    existing = os.environ.get("PATH", "")
    prefix = os.pathsep.join(str(p) for p in bin_dirs)
    os.environ["PATH"] = prefix + os.pathsep + existing


def build_gallery(app: FaceAnalysis) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    embeddings: dict[str, list[np.ndarray]] = defaultdict(list)
    skipped_counts: dict[str, int] = defaultdict(int)

    for person_dir in sorted([p for p in PEOPLE_DIR.iterdir() if p.is_dir()], key=lambda p: p.name):
        person_id = person_dir.name
        for img_path in sorted(person_dir.glob("*.jpg")):
            image = cv2.imread(str(img_path))
            if image is None:
                skipped_counts[person_id] += 1
                continue

            faces = app.get(image)
            if not faces:
                skipped_counts[person_id] += 1
                continue

            # Use the largest detected face in the sample image.
            best_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emb = l2_normalize(best_face.embedding.astype(np.float32))
            embeddings[person_id].append(emb)

    gallery_centroids: dict[str, np.ndarray] = {}
    sample_counts: dict[str, int] = {}
    for person_id, vecs in embeddings.items():
        if not vecs:
            continue
        centroid = l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))
        gallery_centroids[person_id] = centroid
        sample_counts[person_id] = len(vecs)

    return gallery_centroids, sample_counts


def natural_sort_key(path_obj: Path) -> tuple:
    """Sort file names naturally: In2 before In10."""
    parts = re.split(r"(\d+)", path_obj.name)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def format_unknown_id(index: int) -> str:
    return f"{UNKNOWN_ID_PREFIX}{index:04d}"


def clamp_bbox(bbox: tuple[int, int, int, int], image_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
    h, w = image_shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return x1, y1, x2, y2


def detect_and_recognize_faces(
    app: FaceAnalysis,
    image: np.ndarray,
    gallery: dict[str, np.ndarray],
) -> list[tuple[str, float, tuple[int, int, int, int], np.ndarray]]:
    faces = app.get(image)
    if not faces:
        return []

    # Keep only reliable face detections, then sort by horizontal position.
    filtered_faces = []
    for face in faces:
        x1, y1, x2, y2 = [float(v) for v in face.bbox]
        width = x2 - x1
        height = y2 - y1
        det_score = float(getattr(face, "det_score", 1.0))
        if det_score < MIN_DET_SCORE:
            continue
        if width < MIN_FACE_SIDE or height < MIN_FACE_SIDE:
            continue
        filtered_faces.append(face)

    ordered_faces = sorted(filtered_faces, key=lambda f: float(f.bbox[0]))
    if not ordered_faces:
        return []
    recognized_sequence: list[tuple[str, float, tuple[int, int, int, int], np.ndarray]] = []

    for face in ordered_faces:
        emb = l2_normalize(face.embedding.astype(np.float32))
        x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]

        best_id = None
        best_score = -1.0
        for person_id, gallery_emb in gallery.items():
            score = float(np.dot(emb, gallery_emb))
            if score > best_score:
                best_score = score
                best_id = person_id

        if best_id is not None and best_score >= MATCH_THRESHOLD:
            recognized_sequence.append((best_id, best_score, (x1, y1, x2, y2), emb))
        else:
            recognized_sequence.append(("未知", best_score, (x1, y1, x2, y2), emb))

    return recognized_sequence


def compress_unknown_sequence(tokens: list[str]) -> list[str]:
    """Collapse repeated adjacent '未知' entries to one token for readability."""
    if not tokens:
        return tokens

    compressed: list[str] = [tokens[0]]
    for tok in tokens[1:]:
        if tok == "未知" and compressed[-1] == "未知":
            continue
        compressed.append(tok)
    return compressed


def load_draw_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for fp in font_candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, 42)
    return ImageFont.load_default()


def draw_annotations(
    image_bgr: np.ndarray,
    recognized_faces: list[tuple[str, float, tuple[int, int, int, int], np.ndarray]],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)

    for label, _, (x1, y1, x2, y2), _ in recognized_faces:
        color = (60, 220, 60) if not label.startswith(UNKNOWN_ID_PREFIX) else (255, 120, 60)
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=5)

        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        text_w = r - l
        text_h = b - t
        tx1 = x1
        ty1 = max(0, y1 - text_h - 18)
        tx2 = x1 + text_w + 22
        ty2 = ty1 + text_h + 14
        draw.rectangle([(tx1, ty1), (tx2, ty2)], fill=color)
        draw.text((tx1 + 11, ty1 + 6), label, font=font, fill=(0, 0, 0))

    result_rgb = np.array(pil_image)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)


def assign_unknown_id(
    embedding: np.ndarray,
    unknown_profiles: dict[str, dict[str, object]],
    next_unknown_index: int,
) -> tuple[str, int, bool]:
    best_id: str | None = None
    best_score = -1.0

    for uid, profile in unknown_profiles.items():
        centroid = profile["centroid"]
        score = float(np.dot(embedding, centroid))
        if score > best_score:
            best_score = score
            best_id = uid

    if best_id is not None and best_score >= UNKNOWN_REUSE_THRESHOLD:
        profile = unknown_profiles[best_id]
        count = int(profile["count"])
        old_centroid = profile["centroid"]
        new_centroid = l2_normalize((old_centroid * count + embedding) / (count + 1))
        profile["centroid"] = new_centroid
        profile["count"] = count + 1
        return best_id, next_unknown_index, False

    new_id = format_unknown_id(next_unknown_index)
    unknown_profiles[new_id] = {
        "centroid": embedding,
        "count": 1,
    }
    return new_id, next_unknown_index + 1, True


def export_unknown_registry_excel(records: list[dict[str, str]]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "UnknownFaces"

    headers = ["临时编号", "人脸图片", "来源照片文件名", "首次识别时间", "备注"]
    ws.append(headers)
    header_font = Font(bold=True)
    for col_idx in range(1, len(headers) + 1):
        ws.cell(row=1, column=col_idx).font = header_font
        ws.cell(row=1, column=col_idx).alignment = Alignment(horizontal="center", vertical="center")

    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 20
    ws.column_dimensions["C"].width = 24
    ws.column_dimensions["D"].width = 24
    ws.column_dimensions["E"].width = 28

    row = 2
    for rec in records:
        ws.cell(row=row, column=1, value=rec["id"])
        ws.cell(row=row, column=3, value=rec["source_image"])
        ws.cell(row=row, column=4, value=rec["first_seen_time"])
        ws.cell(row=row, column=5, value=rec["remark"])
        ws.row_dimensions[row].height = 86

        crop_path = Path(rec["crop_path"])
        if crop_path.exists():
            xl_img = XLImage(str(crop_path))
            xl_img.width = 96
            xl_img.height = 96
            xl_img.anchor = f"B{row}"
            ws.add_image(xl_img)

        row += 1

    wb.save(UNKNOWN_EXCEL_FILE)


def main() -> None:
    if not PEOPLE_DIR.exists():
        raise FileNotFoundError(f"People directory not found: {PEOPLE_DIR}")
    if not TARGET_DIR.exists():
        raise FileNotFoundError(f"NeedToIndex directory not found: {TARGET_DIR}")

    add_nvidia_runtime_bins_to_path()

    # Load CUDA/cuDNN DLLs from pip-installed NVIDIA runtime packages.
    ort.preload_dlls()

    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=0, det_size=(640, 640))

    gallery, sample_counts = build_gallery(app)
    if not gallery:
        raise RuntimeError("No valid face embeddings were built from data/people.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    UNKNOWN_CROP_DIR.mkdir(parents=True, exist_ok=True)
    draw_font = load_draw_font()

    target_images = sorted(TARGET_DIR.glob("*.jpg"), key=natural_sort_key)
    next_unknown_index = UNKNOWN_ID_START
    unknown_profiles: dict[str, dict[str, object]] = {}
    unknown_records: dict[str, dict[str, str]] = {}
    stats = {
        "known_faces": 0,
        "unknown_faces": 0,
        "no_face_images": 0,
    }
    lines: list[str] = []
    lines.append("# NeedToIndex Recognition Results (Ordered Faces)")
    lines.append(f"# Match threshold: {MATCH_THRESHOLD}")
    lines.append(f"# Detection filters: det_score>={MIN_DET_SCORE}, min_face_side>={MIN_FACE_SIDE}")
    lines.append("# Gallery sample counts: " + ", ".join(f"{pid}:{sample_counts.get(pid, 0)}" for pid in sorted(gallery, key=lambda x: int(x))))
    lines.append(f"# Unknown faces are numbered sequentially from {format_unknown_id(UNKNOWN_ID_START)}")
    lines.append(f"# Unknown reuse threshold: {UNKNOWN_REUSE_THRESHOLD}")
    lines.append("# Columns: PeopleSequence(FirstColumn)\tImageName")
    lines.append("")

    for img_path in target_images:
        image = cv2.imread(str(img_path))
        if image is None:
            lines.append(f"无人脸\t{img_path.name}")
            stats["no_face_images"] += 1
            continue

        matches = detect_and_recognize_faces(app, image, gallery)
        if not matches:
            lines.append(f"无人脸\t{img_path.name}")
            cv2.imwrite(str(ANNOTATED_DIR / img_path.name), image)
            stats["no_face_images"] += 1
            continue

        relabeled_matches: list[tuple[str, float, tuple[int, int, int, int], np.ndarray]] = []
        for pid, score, bbox, emb in matches:
            if pid == "未知":
                uid, next_unknown_index, is_new = assign_unknown_id(emb, unknown_profiles, next_unknown_index)
                pid = uid
                stats["unknown_faces"] += 1

                if is_new:
                    x1, y1, x2, y2 = clamp_bbox(bbox, image.shape)
                    crop = image[y1:y2, x1:x2]
                    crop_path = UNKNOWN_CROP_DIR / f"{uid}.jpg"
                    if crop.size > 0:
                        cv2.imwrite(str(crop_path), crop)
                    unknown_records[uid] = {
                        "id": uid,
                        "crop_path": str(crop_path),
                        "source_image": img_path.name,
                        "first_seen_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "remark": "自动登记",
                    }
            else:
                stats["known_faces"] += 1

            relabeled_matches.append((pid, score, bbox, emb))

        people_tokens = [pid for pid, _, _, _ in relabeled_matches]
        people_sequence = " ".join(people_tokens)
        lines.append(f"{people_sequence}\t{img_path.name}")

        annotated = draw_annotations(image, relabeled_matches, draw_font)
        cv2.imwrite(str(ANNOTATED_DIR / img_path.name), annotated)

    unknown_record_list = [unknown_records[k] for k in sorted(unknown_records.keys())]
    export_unknown_registry_excel(unknown_record_list)

    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")
    run_log_lines = [
        f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Processed images: {len(target_images)}",
        f"Known faces recognized: {stats['known_faces']}",
        f"Unknown face detections: {stats['unknown_faces']}",
        f"Unique unknown IDs: {len(unknown_records)}",
        f"No-face images: {stats['no_face_images']}",
        f"Result txt: {OUTPUT_FILE}",
        f"Annotated folder: {ANNOTATED_DIR}",
        f"Unknown crop folder: {UNKNOWN_CROP_DIR}",
        f"Unknown Excel: {UNKNOWN_EXCEL_FILE}",
    ]
    RUN_LOG_FILE.write_text("\n".join(run_log_lines), encoding="utf-8")

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Saved annotated images to: {ANNOTATED_DIR}")
    print(f"Saved unknown Excel to: {UNKNOWN_EXCEL_FILE}")
    print(f"Saved run log to: {RUN_LOG_FILE}")
    print(f"Processed images: {len(target_images)}")


if __name__ == "__main__":
    main()
