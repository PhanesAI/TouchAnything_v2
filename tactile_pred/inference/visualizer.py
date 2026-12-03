"""2D neutral palmar HandChart rasterizer and 3-panel (RGB / Contact / Gated Intensity) video renderer."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, Mapping, Tuple

import cv2
import numpy as np

from ..geometry import DEFAULT_PALMAR_MASK_PATH, ManoTemplate, load_mano_template, load_palmar_masks


def resize_letterbox_bgr(frame: np.ndarray, width: int = 640, height: int = 480) -> np.ndarray:
    scale = min(width / frame.shape[1], height / frame.shape[0])
    w = round(frame.shape[1] * scale)
    h = round(frame.shape[0] * scale)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    left = (width - w) // 2
    top = (height - h) // 2
    canvas[top : top + h, left : left + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return canvas


class PalmarHandChart:
    """Neutral open-hand 2D palmar chart built from user's MANO template + pure palmar404 masks."""

    def __init__(
        self,
        template: ManoTemplate,
        masks: Mapping[str, np.ndarray],
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        vertices = template.v_template.astype(np.float64)
        faces = template.faces.astype(np.int32)
        if template.j_regressor is None:
            raise ValueError("MANO_RIGHT_lbs.npz must include J_regressor to render the 2D hand chart.")
        joints = template.j_regressor.astype(np.float64) @ vertices

        up = vertices[444] - joints[0]  # wrist -> middle fingertip
        up /= np.linalg.norm(up)
        across = joints[1] - joints[7]  # index base -> pinky base
        across -= up * np.dot(across, up)
        across /= np.linalg.norm(across)
        xy = np.stack((vertices @ across, -vertices @ up), axis=1)
        if xy[745, 0] > np.median(xy[:, 0]):
            xy[:, 0] *= -1.0  # right-hand thumb on viewer's left
        xy -= (xy.max(axis=0) + xy.min(axis=0)) / 2.0
        extent = np.ptp(xy, axis=0)
        scale = min((width / 2.0 - 110.0) / extent[0], (height - 210.0) / extent[1])

        self.background = np.full((height, width, 3), (245, 245, 245), dtype=np.uint8)
        self.entries = []
        selected = np.asarray(masks["full_hand"][0], dtype=bool)
        palmar_faces = faces[selected[faces].all(axis=-1)]

        for hand in range(2):
            pts = xy.copy()
            if hand == 0:
                pts[:, 0] *= -1.0
            pts = pts * scale + [width * (0.25 + 0.5 * hand), height / 2.0]

            outline = np.zeros((height, width), dtype=np.uint8)
            for tri in faces:
                cv2.fillConvexPoly(outline, np.rint(pts[tri] * 16).astype(np.int32), 255, shift=4)
            self.background[outline > 0] = (211, 211, 211)
            contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(self.background, contours, -1, (105, 105, 105), 2, cv2.LINE_AA)

            # Rasterize only triangles whose 3 vertices belong to the approved palmar404 surface.
            ids = np.full((height, width, 3), -1, dtype=np.int32)
            weights = np.zeros((height, width, 3), dtype=np.float32)
            for tri in palmar_faces:
                tri_xy = pts[tri]
                lo = np.maximum(np.floor(tri_xy.min(axis=0)).astype(int), 0)
                hi = np.minimum(np.ceil(tri_xy.max(axis=0)).astype(int), [width - 1, height - 1])
                if (hi < lo).any():
                    continue
                gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
                p = np.stack([gx, gy], axis=-1)
                a, b, c = tri_xy
                den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                if abs(den) < 1e-8:
                    continue
                u = ((b[1] - c[1]) * (p[..., 0] - c[0]) + (c[0] - b[0]) * (p[..., 1] - c[1])) / den
                v = ((c[1] - a[1]) * (p[..., 0] - c[0]) + (a[0] - c[0]) * (p[..., 1] - c[1])) / den
                w = np.stack([u, v, 1.0 - u - v], axis=-1)
                inside = (w >= -1e-6).all(axis=-1)
                ids[gy[inside], gx[inside]] = tri
                weights[gy[inside], gx[inside]] = w[inside]

            yy, xx = np.where(ids[..., 0] >= 0)
            self.entries.append((yy, xx, ids[yy, xx], weights[yy, xx]))

    def render_panels(
        self,
        contact_prob: np.ndarray,
        gated_intensity: np.ndarray,
        hand_valid: np.ndarray,
        *,
        contact_threshold: float = 0.5,
        intensity_display_threshold: float = 0.03,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Render (binary_contact_panel, soft_gated_intensity_panel) as 640x480 BGR images."""
        contact_img = self.background.copy()
        heat_img = self.background.copy()

        for h, (yy, xx, v_ids, bary_w) in enumerate(self.entries):
            contact_img[yy, xx] = (185, 185, 185)
            heat_img[yy, xx] = (185, 185, 185)
            if hand_valid[h]:
                p_vals = (contact_prob[h, v_ids] * bary_w).sum(axis=-1)
                q_vals = (gated_intensity[h, v_ids] * bary_w).sum(axis=-1)
                contact_img[yy[p_vals >= contact_threshold], xx[p_vals >= contact_threshold]] = (0, 150, 245)

                # Display-only spatial smoothing restricted to palmar raster mask.
                field = np.zeros((self.height, self.width), dtype=np.float32)
                mask = np.zeros_like(field)
                field[yy, xx] = q_vals
                mask[yy, xx] = 1.0
                smooth = (cv2.GaussianBlur(field, (0, 0), 2.5) / np.maximum(cv2.GaussianBlur(mask, (0, 0), 2.5), 1e-8))[yy, xx]
                colors = cv2.applyColorMap(np.uint8(np.clip(smooth, 0.0, 1.0) * 255).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
                active = smooth >= intensity_display_threshold
                heat_img[yy[active], xx[active]] = colors[active]

            label = ("LEFT HAND" if h == 0 else "RIGHT HAND") + ("" if hand_valid[h] else " UNKNOWN")
            for panel in (contact_img, heat_img):
                cv2.putText(panel, label, (12 + 320 * h, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 1, cv2.LINE_AA)

        bar = cv2.applyColorMap(np.linspace(0, 255, 560, dtype=np.uint8)[None, :], cv2.COLORMAP_TURBO)
        heat_img[442:456, 40:600] = np.repeat(bar, 14, axis=0)
        for x, txt in ((40, "0"), (300, "0.5"), (590, "1")):
            cv2.putText(heat_img, txt, (x, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 35, 35), 1, cv2.LINE_AA)
        return contact_img, heat_img


def render_prediction_video(
    video_path: str | Path,
    predictions: Mapping[str, Any],
    output_mp4: str | Path,
    *,
    mano_right_lbs: str | Path,
    palmar_mask_path: str | Path = DEFAULT_PALMAR_MASK_PATH,
    preview_jpg: str | Path | None = None,
    contact_threshold: float = 0.5,
    intensity_display_threshold: float = 0.03,
) -> Dict[str, Any]:
    """Render 1920x540 3-panel comparison video (Original RGB | Contact>=0.5 | Soft-Gated Intensity [0,1])."""
    template = load_mano_template(mano_right_lbs)
    masks = load_palmar_masks(palmar_mask_path)
    chart = PalmarHandChart(template, masks)

    probs = predictions["contact_probability"]
    gated = predictions["gated_intensity_01"]
    hand_valid = predictions["mano_valid"]
    fps = float(predictions["fps"])
    n_frames = len(probs)

    out_path = Path(output_mp4).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {video_path}")

    ffmpeg = shutil.which("ffmpeg")
    proc = None
    cv_writer = None
    tmp_path = out_path.with_suffix(".tmp.mp4")

    if ffmpeg:
        proc = subprocess.Popen(
            [
                ffmpeg, "-nostdin", "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x540", "-r", str(fps),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
                "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(tmp_path),
            ],
            stdin=subprocess.PIPE,
        )
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cv_writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (1920, 540))

    try:
        for i in range(n_frames):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Failed decoding frame {i}/{n_frames} during rendering")
            c_panel, h_panel = chart.render_panels(
                probs[i],
                gated[i],
                hand_valid[i],
                contact_threshold=contact_threshold,
                intensity_display_threshold=intensity_display_threshold,
            )
            canvas = np.full((540, 1920, 3), 24, dtype=np.uint8)
            canvas[60:, :640] = resize_letterbox_bgr(bgr)
            canvas[60:, 640:1280] = c_panel
            canvas[60:, 1280:] = h_panel

            cv2.putText(canvas, "Original RGB | TouchAnything v2", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"2D Contact >= {contact_threshold:.2f}", (652, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(canvas, "2D Gated Relative Intensity [0,1] (NOT kPa)", (1292, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"frame {i}/{n_frames - 1} | {i / fps:.2f}s | palmar404 only | no extra temporal filter",
                (12, 49),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

            if proc is not None and proc.stdin is not None:
                proc.stdin.write(canvas.tobytes())
            elif cv_writer is not None:
                cv_writer.write(canvas)

            if preview_jpg is not None and i == n_frames // 2:
                cv2.imwrite(str(preview_jpg), canvas)
    finally:
        cap.release()
        if proc is not None:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg encoding failed")
        if cv_writer is not None:
            cv_writer.release()

    tmp_path.replace(out_path)
    return {"output_mp4": str(out_path), "frames": n_frames, "fps": fps, "encoder": "ffmpeg" if ffmpeg else "opencv"}
