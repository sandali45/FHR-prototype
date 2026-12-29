from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def clean_preview(image: Image.Image) -> Image.Image:
    gray = np.array(image.convert("L"))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return Image.fromarray(enhanced)


def model_tensor(image: Image.Image, img_height=64, max_width=1600):
    image = image.convert("L")
    width, height = image.size

    resized_width = max(
        8,
        int(round(width * (img_height / max(height, 1)))),
    )
    resized_width = min(resized_width, max_width)

    image = image.resize(
        (resized_width, img_height),
        Image.Resampling.LANCZOS,
    )

    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = 1.0 - arr
    arr = (arr - 0.5) / 0.5
    return arr, resized_width


def segment_handwriting_lines(image: Image.Image):
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    h, w = gray.shape

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((2, 2), np.uint8),
    )

    kernel_w = max(22, min(90, w // 18))
    merged = cv2.dilate(
        binary,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 5)),
        iterations=1,
    )

    contours, _ = cv2.findContours(
        merged,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < max(25, int(w * 0.06)):
            continue
        if bh < 8:
            continue

        pad_x = max(8, int(bh * 0.55))
        pad_y = max(5, int(bh * 0.35))

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        boxes.append((x1, y1, x2, y2))

    boxes.sort(key=lambda b: (b[1], b[0]))

    merged_boxes = []
    for box in boxes:
        if not merged_boxes:
            merged_boxes.append(list(box))
            continue

        px1, py1, px2, py2 = merged_boxes[-1]
        x1, y1, x2, y2 = box

        overlap = min(py2, y2) - max(py1, y1)
        min_h = min(py2 - py1, y2 - y1)

        if overlap > 0.45 * max(min_h, 1):
            merged_boxes[-1] = [
                min(px1, x1),
                min(py1, y1),
                max(px2, x2),
                max(py2, y2),
            ]
        else:
            merged_boxes.append(list(box))

    if len(merged_boxes) <= 1 or len(merged_boxes) > 30:
        return [(image.convert("RGB"), (0, 0, w, h))]

    result = []
    for x1, y1, x2, y2 in merged_boxes:
        crop = image.crop((x1, y1, x2, y2)).convert("RGB")
        result.append((crop, (x1, y1, x2, y2)))

    return result
