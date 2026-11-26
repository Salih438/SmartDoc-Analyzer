"""Pointer-based corner selection on the EXIF-corrected source image."""

from __future__ import annotations

from base64 import b64encode

import cv2
import numpy as np
import streamlit as st

from app.components.image_viewer import preview_image
from app.i18n import t


_EDITOR = st.components.v2.component(
    "smartdoc_corner_editor",
    html="""
    <canvas tabindex="0" role="group" aria-describedby="corner-keys" hidden></canvas>
    <small id="corner-keys">Klavyeyle düzenlemek için 1–4 ile köşeyi seçin, ok tuşlarıyla taşıyın. Shift daha büyük adım atar.</small>
    <div class="corner-actions">
      <button type="button" data-action="clear"></button>
      <button type="button" data-action="automatic"></button>
      <button type="button" data-action="cancel"></button>
      <button type="button" data-action="apply"></button>
    </div>
    """,
    css="""
    canvas {
      display: block; width: auto; height: auto; max-width: 100%;
      max-height: 66vh; margin: auto; touch-action: none; cursor: crosshair;
      border-radius: var(--st-base-radius);
    }
    canvas[hidden], button[hidden] { display: none; }
    .corner-actions { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .65rem; }
    button {
      font: inherit; min-height: 44px; padding: .35rem .8rem;
      color: var(--st-text-color); background: var(--st-background-color);
      border: 1px solid var(--st-border-color); border-radius: var(--st-button-radius);
      cursor: pointer;
    }
    button[data-action="apply"] {
      color: var(--st-background-color); background: var(--st-primary-color);
    }
    button:disabled { opacity: .55; cursor: default; }
    :focus-visible { outline: 3px solid var(--st-primary-color); outline-offset: 2px; }
    """,
    js="""
    const editors = new WeakMap();

    export default function ({ data, parentElement, setTriggerValue }) {
      const canvas = parentElement.querySelector("canvas");
      const controls = Object.fromEntries(
        Array.from(parentElement.querySelectorAll("button"), button => [button.dataset.action, button])
      );
      const ctx = canvas.getContext("2d");
      let editor = editors.get(canvas);
      if (!editor) {
        editor = { photo: new Image(), points: [], pointer: null, index: null };
        editors.set(canvas, editor);
      }
      const seed = JSON.stringify(data.points);
      if (editor.seed !== seed) {
        editor.points = JSON.parse(seed);
        editor.seed = seed;
      }
      const sourceW = Math.max(1, data.width - 1);
      const sourceH = Math.max(1, data.height - 1);
      const clamp = value => Math.max(0, Math.min(1, value));
      function pointAt(event, bounds) {
        return [
          clamp((event.clientX - bounds.left) / bounds.width) * sourceW,
          clamp((event.clientY - bounds.top) / bounds.height) * sourceH,
        ];
      }
      function paint() {
        controls.apply.disabled = editor.points.length !== 4;
        controls.clear.disabled = !editor.points.length;
        if (!editor.photo.complete || !editor.photo.naturalWidth) return;
        canvas.hidden = false;
        canvas.width = editor.photo.naturalWidth;
        canvas.height = editor.photo.naturalHeight;
        ctx.drawImage(editor.photo, 0, 0);
        const unit = canvas.width / (canvas.clientWidth || canvas.width);
        const view = editor.points.map(([x, y]) => [
          x * (canvas.width - 1) / sourceW, y * (canvas.height - 1) / sourceH,
        ]);
        if (view.length > 1) {
          ctx.beginPath();
          view.forEach(([x, y], i) => i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y));
          if (view.length === 4) {
            ctx.closePath();
            ctx.fillStyle = "#4f46e526";
            ctx.fill();
          }
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 5 * unit;
          ctx.stroke();
          ctx.strokeStyle = "#4f46e5";
          ctx.lineWidth = 2.5 * unit;
          ctx.stroke();
        }
        view.forEach(([x, y], index) => {
          ctx.beginPath();
          ctx.arc(x, y, 14 * unit, 0, 2 * Math.PI);
          ctx.fillStyle = canvas.matches(":focus-visible") && index === editor.active ? "#4f46e5" : "#312e81";
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2 * unit;
          ctx.stroke();
          ctx.font = "bold " + 13 * unit + "px sans-serif";
          ctx.fillStyle = "#ffffff";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(index + 1), x, y);
        });
      }
      canvas.setAttribute("aria-label", data.label);
      canvas.onfocus = canvas.onblur = paint;
      canvas.onkeydown = event => {
        if (/^[1-4]$/.test(event.key)) {
          const index = Number(event.key) - 1;
          if (index > editor.points.length) return;
          if (index === editor.points.length) {
            const [x, y] = [[.15,.15],[.85,.15],[.85,.85],[.15,.85]][index];
            editor.points.push([x * sourceW, y * sourceH]);
          }
          editor.active = index;
        } else {
          const offset = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]}[event.key];
          if (!offset || !editor.points[editor.active]) return;
          const [x, y] = editor.points[editor.active];
          const step = event.shiftKey ? 10 : 1;
          editor.points[editor.active] = [Math.max(0, Math.min(sourceW, x + offset[0]*step)),
                                          Math.max(0, Math.min(sourceH, y + offset[1]*step))];
        }
        event.preventDefault();
        paint();
      };
      for (const [name, button] of Object.entries(controls)) button.textContent = data.labels[name];
      controls.automatic.hidden = !data.hasAutomatic;
      controls.clear.onclick = () => { editor.points = []; paint(); };
      controls.cancel.onclick = () => setTriggerValue("action", { type: "cancel" });
      controls.automatic.onclick = () => setTriggerValue("action", { type: "automatic" });
      controls.apply.onclick = () => setTriggerValue("action", { type: "apply", points: editor.points });
      canvas.onpointerdown = event => {
        if (editor.pointer !== null || event.button !== 0) return;
        const bounds = canvas.getBoundingClientRect();
        const point = pointAt(event, bounds);
        const distances = editor.points.map(([x, y]) =>
          Math.hypot((x - point[0]) * bounds.width / sourceW, (y - point[1]) * bounds.height / sourceH));
        const nearest = Math.min(...distances);
        let index = nearest <= 24 ? distances.indexOf(nearest) : -1;
        if (index < 0) {
          if (editor.points.length === 4) return;
          index = editor.points.push(point) - 1;
        }
        editor.pointer = event.pointerId;
        editor.index = index;
        editor.active = index;
        canvas.setPointerCapture(event.pointerId);
        paint();
      };
      canvas.onpointermove = event => {
        if (event.pointerId !== editor.pointer) return;
        editor.points[editor.index] = pointAt(event, canvas.getBoundingClientRect());
        paint();
      };
      canvas.onpointerup = canvas.onlostpointercapture = event => {
        if (event.pointerId === editor.pointer) editor.pointer = editor.index = null;
      };
      editor.photo.onload = paint;
      if (editor.photo.src !== data.image) editor.photo.src = data.image;
      if (!editor.resize) {
        editor.resize = new ResizeObserver(() => {
          if (canvas.clientWidth && canvas.clientWidth !== editor.lastWidth) {
            editor.lastWidth = canvas.clientWidth;
            editor.repaint();
          }
        });
        editor.resize.observe(canvas);
      }
      editor.repaint = paint;
      paint();
      return () => editor.resize.disconnect();
    }
    """,
)


@st.cache_data(show_spinner=False, max_entries=8)
def _image_url(_image: np.ndarray, content_key: str) -> str:
    shown = preview_image(_image, max_dimension=1200)
    encoded, buffer = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not encoded:
        raise ValueError(t("scan_page_error"))
    return "data:image/jpeg;base64," + b64encode(buffer).decode("ascii")


def corner_editor(
    image: np.ndarray, content_key: str, points: list[tuple[float, float]],
    has_automatic: bool, *, key: str,
) -> dict | None:
    height, width = image.shape[:2]
    result = _EDITOR(
        key=key,
        data={
            "image": _image_url(image, content_key), "width": width, "height": height,
            "points": points, "hasAutomatic": has_automatic, "label": t("corner_edit"),
            "labels": {name: t(f"corner_{name}") for name in ("clear", "automatic", "cancel", "apply")},
        },
        on_action_change=lambda: None,
    )
    return result.action
