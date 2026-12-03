import glob
import os
from pathlib import Path

import cv2
from doclayout_yolo import YOLOv10

# ------------------------------ CONFIG ------------------------------
ROOT_IMAGES_DIR = "temp/Design of Analog CMOS (2nd Ed), Razavi/pdf2img"
from paths import DATA_ROOT, MODELS_DIR
import torch

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

MODEL_PATH = str(MODELS_DIR / "doclayout_yolo_docstructbench_imgsz1024.pt")
OUTPUT_ROOT = str(DATA_ROOT / "temp")

IMG_SIZE = 1024
CONF_THRES = 0.2
# -------------------------------------------------------------------


def find_image_paths(root_dir: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(root_dir, ext)))
    return sorted(paths)


def get_book_name(root_dir: str) -> str:
    root_path = Path(root_dir)
    if root_path.name.lower() == "pdf2img":
        return root_path.parent.name
    return root_path.name


def get_page_stem(image_path: str) -> str:
    return Path(image_path).stem


def get_output_dir(root_dir: str) -> str:
    book_name = get_book_name(root_dir)
    out_dir = Path(OUTPUT_ROOT) / book_name / "img2fig"
    out_dir.mkdir(parents=True, exist_ok=True)
    return str(out_dir)


def get_class_name(names, cls_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(cls_id, cls_id))
    if isinstance(names, (list, tuple)) and cls_id < len(names):
        return str(names[cls_id])
    return str(cls_id)


def crop_and_save(img_bgr, box_xyxy, out_dir, base_name, det_idx, conf):
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    h, w = img_bgr.shape[:2]
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return

    crop = img_bgr[y1:y2, x1:x2]
    out_path = os.path.join(out_dir, f"{base_name}_det{det_idx:03d}.png")
    cv2.imwrite(out_path, crop)


def process_image(model: YOLOv10, image_path: str, out_dir: str):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"[WARN] Could not read image: {image_path}")
        return

    base_name = get_page_stem(image_path)
    results = model.predict(
        image_path,
        imgsz=IMG_SIZE,
        conf=CONF_THRES,
        device=DEVICE,
    )
    if not results:
        print(f"[INFO] No results for: {image_path}")
        return

    names = getattr(results[0], "names", None) or getattr(model, "names", None)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        print(f"[INFO] No boxes for: {image_path}")
        return

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)

    det_count = 0
    for i in range(xyxy.shape[0]):
        cls_id = int(clss[i])
        cls_name = get_class_name(names, cls_id).lower()
        if cls_name != "figure":
            continue
        det_count += 1
        crop_and_save(img_bgr, xyxy[i], out_dir, base_name, det_count, float(confs[i]))

    print(f"[OK] {image_path} -> saved {det_count} figure crops into: {out_dir}")


def extract_figures_from_images(root_images_dir: str) -> str:
    out_dir = get_output_dir(root_images_dir)
    existing_figs = find_image_paths(out_dir)
    if existing_figs:
        print(f"[INFO] Figure crops already exist for '{get_book_name(root_images_dir)}'. Skipping img2fig.")
        return out_dir

    all_images = find_image_paths(root_images_dir)
    if not all_images:
        print(f"[INFO] No images found under: {root_images_dir}")
        return ""

    print("[INFO] Loading doclayout YOLO model...")
    model = YOLOv10(MODEL_PATH)

    print(f"[INFO] Found {len(all_images)} images. Saving to: {out_dir}")
    for img_path in all_images:
        process_image(model, img_path, out_dir)

    print("[DONE] All images processed.")
    return out_dir


def main():
    extract_figures_from_images(ROOT_IMAGES_DIR)


if __name__ == "__main__":
    main()
