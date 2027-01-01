"""Pluggable image-generation API stub.

The ``image_api`` multimodal backend goes through this module. Concretely,
``generate_image(...)`` returns either:
  - a usable image reference (HTTP/HTTPS URL or a local path the markdown
    viewer can read), so downstream embeds it as ``![alt](path)``, OR
  - ``None`` when the API is not configured / failed / disabled. The mm
    renderer then falls back to ``CONFIG.mm_default_backend``.

Wire your real provider (nano-banana / DALL-E / SDXL / Imagen / MidJourney /
Stable Diffusion endpoint) into ``_call_provider`` and return the URL or
local path. Until that's done, the function intentionally returns ``None``
so the rest of the pipeline keeps working — every other backend continues
to function normally.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
from pathlib import Path
from typing import Optional

from seer.core.config import CONFIG
from seer.utils.llm import openai_client_kwargs


logger = logging.getLogger("survey_image_gen")
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


DEFAULT_IMAGE_SIZE = "1024x1024"
LAYOUT_HINT = (
    " Render a compact paper-friendly scientific figure that uses the canvas efficiently: "
    "make the main diagram fill most of the image area, minimize empty margins and blank "
    "background space, keep the composition tight, and avoid large unused whitespace."
)
CONTENT_CROP_PADDING_PX = 24
CONTENT_CROP_BG_TOLERANCE = 16
CONTENT_CROP_MIN_REDUCTION_PX = 40


def is_available() -> bool:
    """True iff the image API has the minimum config to run."""
    return bool(
        (CONFIG.mm_image_api_url or "").strip() or
        (CONFIG.mm_image_api_key or "").strip()
    )


def crop_image_to_content(
    image_path: Path,
    *,
    padding_px: int = CONTENT_CROP_PADDING_PX,
    bg_tolerance: int = CONTENT_CROP_BG_TOLERANCE,
    min_reduction_px: int = CONTENT_CROP_MIN_REDUCTION_PX,
) -> bool:
    """Crop away near-uniform outer margins while preserving a small padding.

    Returns True when the file was rewritten with a smaller crop.
    """
    try:
        from PIL import Image
    except Exception as e:
        logger.warning("[ImageGen] content-aware crop skipped (Pillow unavailable): %s", e)
        return False

    try:
        with Image.open(image_path) as im:
            src = im.convert("RGBA")
            width, height = src.size
            if width <= 4 or height <= 4:
                return False

            corners = [
                src.getpixel((0, 0)),
                src.getpixel((width - 1, 0)),
                src.getpixel((0, height - 1)),
                src.getpixel((width - 1, height - 1)),
            ]
            bg = tuple(
                int(sum(px[i] for px in corners) / len(corners))
                for i in range(4)
            )

            def _is_background(px: tuple[int, int, int, int]) -> bool:
                if px[3] <= 12:
                    return True
                return all(abs(int(px[i]) - bg[i]) <= bg_tolerance for i in range(3))

            left = 0
            while left < width:
                if any(not _is_background(src.getpixel((left, y))) for y in range(height)):
                    break
                left += 1

            right = width - 1
            while right >= left:
                if any(not _is_background(src.getpixel((right, y))) for y in range(height)):
                    break
                right -= 1

            top = 0
            while top < height:
                if any(not _is_background(src.getpixel((x, top))) for x in range(width)):
                    break
                top += 1

            bottom = height - 1
            while bottom >= top:
                if any(not _is_background(src.getpixel((x, bottom))) for x in range(width)):
                    break
                bottom -= 1

            if left >= right or top >= bottom:
                return False

            crop_box = (
                max(0, left - padding_px),
                max(0, top - padding_px),
                min(width, right + 1 + padding_px),
                min(height, bottom + 1 + padding_px),
            )
            new_width = crop_box[2] - crop_box[0]
            new_height = crop_box[3] - crop_box[1]
            if (width - new_width) < min_reduction_px and (height - new_height) < min_reduction_px:
                return False

            cropped = im.crop(crop_box)
            cropped.save(image_path)
            logger.info(
                "[ImageGen] content-aware cropped %s: %dx%d -> %dx%d",
                image_path.name,
                width,
                height,
                new_width,
                new_height,
            )
            return True
    except Exception as e:
        logger.warning("[ImageGen] content-aware crop failed for %s: %s", image_path, e)
        return False


async def _call_provider(
    prompt: str,
    *,
    timeout: float,
    out_dir: Optional[Path],
) -> Optional[str]:
    """Provider-specific OpenAI-compatible image generation call.

    Expected behaviour:
      - On success, return a string the markdown renderer can embed:
          • a publicly reachable HTTP(S) URL, OR
          • a path on disk relative to the run directory (so the report
            keeps working even when shipped offline).
      - On any error or when no provider is configured, return ``None``
        and log a warning. Do NOT raise — callers handle ``None`` as a
        graceful fallback signal.
    """
    api_url = (CONFIG.mm_image_api_url or "").strip()
    api_key = (CONFIG.mm_image_api_key or "").strip()
    api_model = (CONFIG.mm_image_api_model or "gpt-image-2").strip()

    if not (api_url or api_key):
        logger.warning("[ImageGen] image API is unconfigured")
        return None

    def _sync_generate() -> bytes:
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError(f"openai package unavailable: {e}") from e

        client_kwargs = openai_client_kwargs(
            api_key=api_key or None,
            base_url=api_url,
        )
        client = OpenAI(**client_kwargs)
        result = client.images.generate(
            model=api_model,
            prompt=prompt,
        )
        data = (getattr(result, "data", None) or [])
        if not data:
            raise RuntimeError("image API returned empty data")
        b64_json = getattr(data[0], "b64_json", "") or ""
        if not b64_json:
            raise RuntimeError("image API response missing b64_json")
        return base64.b64decode(b64_json)

    try:
        image_bytes = await asyncio.wait_for(
            asyncio.to_thread(_sync_generate),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning("[ImageGen] image generation timed out")
        return None
    except Exception as e:
        logger.warning(f"[ImageGen] image generation failed: {e}")
        return None

    target_dir = out_dir or (Path.cwd() / "mm-assets")
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(
            f"{api_model}|{DEFAULT_IMAGE_SIZE}|{prompt}".encode("utf-8")
        ).hexdigest()[:10]
        fpath = target_dir / f"image-api-{digest}.png"
        fpath.write_bytes(image_bytes)
        crop_image_to_content(fpath)
        try:
            return fpath.relative_to(target_dir.parent).as_posix()
        except Exception:
            return str(fpath)
    except Exception as e:
        logger.warning(f"[ImageGen] failed to write image to disk: {e}")
        return None


async def generate_image(
    prompt: str,
    *,
    out_dir: Optional[Path] = None,
    max_retry: int = 3,
) -> Optional[str]:
    """Generate one image and return a reference (URL or relative path).

    Returns ``None`` to signal "fall back to another backend".
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return None
    if not is_available():
        logger.info("[ImageGen] image_api backend selected but unconfigured — "
                    "downstream will fall back.")
        return None
    effective_prompt = prompt + LAYOUT_HINT
    timeout = float(CONFIG.mm_image_api_timeout)
    attempts = max(1, int(max_retry))
    for attempt in range(1, attempts + 1):
        try:
            result = await _call_provider(
                effective_prompt, timeout=timeout, out_dir=out_dir
            )
            if result:
                if attempt > 1:
                    logger.info(
                        "[ImageGen] image generation succeeded on retry %d/%d",
                        attempt,
                        attempts,
                    )
                return result
        except Exception as e:
            logger.warning(f"[ImageGen] generate_image error (attempt {attempt}/{attempts}): {e}")
        if attempt < attempts:
            logger.warning("[ImageGen] retrying image generation (%d/%d)", attempt + 1, attempts)
    return None


def crop_existing_image_api_assets(mm_assets_dir: Path) -> int:
    """Post-process existing image-api assets in one run directory."""
    mm_assets_dir = Path(mm_assets_dir)
    if not mm_assets_dir.exists():
        return 0
    count = 0
    for path in sorted(mm_assets_dir.glob("image-api-*.*")):
        if crop_image_to_content(path):
            count += 1
    logger.info("[ImageGen] content-aware crop processed %d file(s) in %s", count, mm_assets_dir)
    return count
