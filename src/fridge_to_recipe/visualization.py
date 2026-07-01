"""Drawing helpers for visualising ingredient detections on an image."""

from __future__ import annotations

from pathlib import Path

from .detection import Detection, IngredientDetector


def _confidence_color(score: float) -> tuple[int, int, int]:
    """Map a confidence score to an RGB colour (green = high, red = low)."""
    if score >= 0.8:
        return (0, 255, 0)
    if score >= 0.6:
        return (255, 255, 0)
    if score >= 0.5:
        return (255, 165, 0)
    return (255, 0, 0)


def draw_detections(
    image_path: str | Path,
    detections: list[Detection],
    output_path: str | Path | None = None,
) -> Path:
    """Draw labelled, confidence-coloured boxes and save the annotated image.

    Returns the path to the written file.
    """
    import cv2

    image_path = Path(image_path)
    if output_path is None:
        output_path = image_path.with_name(f"{image_path.stem}_annotated{image_path.suffix}")
    output_path = Path(output_path)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image from '{image_path}'")

    canvas = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det.box.astype(int)
        color = _confidence_color(det.score)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

        label = f"{i}. {det.name} {det.score * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.7, 2)
        label_y = max(y1 - 5, text_h + 5)
        cv2.rectangle(
            canvas,
            (x1, label_y - text_h - 5),
            (x1 + text_w + 10, label_y + baseline),
            (255, 255, 255),
            -1,
        )
        cv2.putText(canvas, label, (x1 + 5, label_y), font, 0.7, color, 2)

    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return output_path


def annotate_image(
    image_path: str | Path,
    detector: IngredientDetector,
    output_path: str | Path | None = None,
) -> Path:
    """Run detection and draw the results in one call."""
    detections = detector.detect(image_path)
    return draw_detections(image_path, detections, output_path)
