"""
Character-to-image rendering, multi-font discovery, and sequence-level visual augmentations
for the H-Net Visual World Model Planner.

Every sampled text sequence receives a consistent `SequenceStyle` (font, background color,
foreground/text color, subtle background gradient, font size, rotation, baseline shift,
stroke width, optional Gaussian blur) BEFORE each character is converted to an RGB image tile.
During evaluation, prompt, intermediate, goal, and the full 95-character nearest-neighbor
decoding codebook are rendered under the exact same `SequenceStyle`.
"""

from dataclasses import dataclass, replace
import importlib.util
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn.functional as F


# 95 printable ASCII characters: ' ' (32) through '~' (126)
CHAR_VOCAB: str = "".join(chr(c) for c in range(32, 127))
VOCAB_SIZE: int = len(CHAR_VOCAB)
CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(CHAR_VOCAB)}
IDX_TO_CHAR: dict[int, str] = {i: ch for i, ch in enumerate(CHAR_VOCAB)}

_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\r": " ",
        "\n": " ",
        "\t": " ",
    }
)

_FONT_BLACKLIST_SUBSTRINGS = (
    "fontawesome",
    "fa-solid",
    "fa-regular",
    "fa-brands",
    "emoji",
    "dingbat",
    "symbol",
    "wingding",
    "webding",
    "stixsiz",
    "stixnonuni",
    "cmex",
    "cmsy",
    "cmmi",
    "katex_size",
    "katex_ams",
    "katex_math",
    "katex_script",
    "katex_caligraphic",
    "katex_fraktur",
    "math",
    "opensymbol",
)


def normalize_text(text: str) -> str:
    """
    Normalizes raw corpus text into clean printable ASCII characters in `CHAR_VOCAB`,
    collapsing repeated whitespace so every character has a distinct visual rendering.
    """
    text = text.translate(_UNICODE_REPLACEMENTS)
    out: List[str] = []
    prev_space = False
    for ch in text:
        if ch in CHAR_TO_IDX:
            if ch == " ":
                if not prev_space:
                    out.append(" ")
                prev_space = True
            else:
                out.append(ch)
                prev_space = False
    return "".join(out)


def text_to_ids(text: str, normalize: bool = True) -> List[int]:
    if normalize:
        text = normalize_text(text)
    return [CHAR_TO_IDX[ch] for ch in text if ch in CHAR_TO_IDX]


def ids_to_text(ids: Sequence[int]) -> str:
    return "".join(IDX_TO_CHAR.get(int(i), "?") for i in ids)


def _validate_font_file(path: str) -> bool:
    """
    Verifies that a TrueType/OpenType font renders distinct, non-blank glyphs across
    uppercase, lowercase, digits, and punctuation (rejecting symbol/icon/tofu fonts).
    """
    lower = os.path.basename(path).lower()
    if any(bad in lower for bad in _FONT_BLACKLIST_SUBSTRINGS):
        return False

    try:
        font = ImageFont.truetype(path, 20)
    except Exception:
        return False

    test_chars = ["A", "a", "g", "Q", "7", "?", "(", "&", "."]
    rendered = []
    for ch in test_chars:
        im = Image.new("L", (32, 32), 0)
        dr = ImageDraw.Draw(im)
        try:
            dr.text((6, 4), ch, fill=255, font=font)
        except Exception:
            return False
        arr = np.asarray(im, dtype=np.int32)
        if arr.sum() < 40:
            return False
        rendered.append(arr)

    # Reject fonts that render identical tofu/missing boxes for different glyphs
    for i in range(len(rendered)):
        for j in range(i + 1, len(rendered)):
            if np.abs(rendered[i] - rendered[j]).sum() < 150:
                return False
    return True


def _default_font_search_dirs(extra_dirs: Optional[Sequence[str]] = None) -> List[str]:
    dirs: List[str] = []
    if extra_dirs:
        dirs.extend(str(d) for d in extra_dirs if d)

    repo_fonts = Path(__file__).resolve().parents[2] / "assets" / "fonts"
    if repo_fonts.is_dir():
        dirs.append(str(repo_fonts))

    for sys_dir in (
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.expanduser("~/.fonts"),
        os.path.expanduser("~/.local/share/fonts"),
    ):
        if os.path.isdir(sys_dir):
            dirs.append(sys_dir)

    # Also discover fonts bundled with standard ML packages on Kaggle/Colab
    # using importlib.util.find_spec (instant, no heavy package imports!)
    for pkg_name, rel_subpath in (
        ("matplotlib", os.path.join("mpl-data", "fonts")),
        ("cv2", os.path.join("qt", "fonts")),
        ("pygame", ""),
        ("gradio", os.path.join("templates", "frontend", "assets")),
        ("panel", os.path.join("dist", "bundled")),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec is None or not spec.origin:
                continue
            base = os.path.dirname(spec.origin)
            cand = os.path.join(base, rel_subpath) if rel_subpath else base
            if os.path.isdir(cand):
                dirs.append(cand)
        except Exception:
            pass

    return dirs


class FontLibrary:
    """
    Discovers and validates a diverse pool of Latin TrueType/OpenType fonts available
    in the runtime environment (Kaggle/Colab/Linux/macOS + optional custom font dir).
    """

    def __init__(
        self,
        extra_font_dirs: Optional[Sequence[str]] = None,
        max_fonts: Optional[int] = None,
    ) -> None:
        search_dirs = _default_font_search_dirs(extra_font_dirs)
        candidates: List[str] = []
        for d in search_dirs:
            for root, _, files in os.walk(d):
                for fname in files:
                    if fname.lower().endswith((".ttf", ".otf")):
                        candidates.append(os.path.join(root, fname))

        seen_names: set[str] = set()
        self.font_paths: List[str] = []
        self.font_names: List[str] = []

        for path in sorted(candidates):
            stem = Path(path).stem
            # Strip Vite/Webpack content hashes (e.g. KaTeX_Main-Regular-ypZvNtVU)
            norm_key = stem.lower()
            parts = norm_key.rsplit("-", 1)
            if len(parts) == 2 and len(parts[1]) == 8 and parts[1].isalnum() and not parts[1].isalpha():
                norm_key = parts[0]
            if norm_key in seen_names:
                continue
            if _validate_font_file(path):
                seen_names.add(norm_key)
                self.font_paths.append(path)
                self.font_names.append(stem)
                if max_fonts is not None and len(self.font_paths) >= max_fonts:
                    break

        # Guaranteed fallback if running in a minimal container with zero TTF fonts
        if not self.font_paths:
            self.font_paths = [None]  # type: ignore[list-item]
            self.font_names = ["PIL-Default"]

    def __len__(self) -> int:
        return len(self.font_paths)

    def summary(self, max_show: int = 12) -> str:
        shown = ", ".join(self.font_names[:max_show])
        extra = f", ... (+{len(self.font_names) - max_show} more)" if len(self.font_names) > max_show else ""
        return f"{len(self.font_names)} fonts [{shown}{extra}]"


@dataclass(frozen=True)
class SequenceStyle:
    """Visual augmentation parameters shared across every character in a sequence."""

    font_path: Optional[str]
    font_name: str
    font_size: int
    bg_color: Tuple[int, int, int]
    fg_color: Tuple[int, int, int]
    bg_gradient: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    angle: float = 0.0
    shift_x: int = 0
    shift_y: int = 0
    stroke_width: int = 0
    blur_radius: float = 0.0
    noise_std: float = 0.0

    def clean_copy(self) -> "SequenceStyle":
        """Returns an identical style with zero random pixel noise (for eval codebook)."""
        return replace(self, noise_std=0.0)

    def hex_bg(self) -> str:
        return "#{:02x}{:02x}{:02x}".format(*self.bg_color)

    def hex_fg(self) -> str:
        return "#{:02x}{:02x}{:02x}".format(*self.fg_color)


def _luminance(rgb: Tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _sample_contrasting_colors(rng: np.random.Generator) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Samples a diverse (bg_color, fg_color) RGB pair spanning light, dark, and colored themes
    while guaranteeing strong perceptual contrast so characters remain legible.
    """
    mode = float(rng.random())
    if mode < 0.35:
        # Light / paper / pastel background + dark text
        bg = tuple(int(v) for v in rng.integers(185, 256, size=3))
        fg = tuple(int(v) for v in rng.integers(0, 95, size=3))
        return bg, fg  # type: ignore[return-value]
    if mode < 0.65:
        # Dark / terminal background + bright text
        bg = tuple(int(v) for v in rng.integers(0, 75, size=3))
        fg = tuple(int(v) for v in rng.integers(165, 256, size=3))
        return bg, fg  # type: ignore[return-value]

    # Arbitrary colorful background + strongly contrasting foreground
    for _ in range(32):
        bg = tuple(int(v) for v in rng.integers(0, 256, size=3))
        fg = tuple(int(v) for v in rng.integers(0, 256, size=3))
        rgb_dist = float(np.linalg.norm(np.array(bg, dtype=np.float32) - np.array(fg, dtype=np.float32)))
        lum_diff = abs(_luminance(bg) - _luminance(fg))
        if rgb_dist >= 135.0 and lum_diff >= 75.0:
            return bg, fg  # type: ignore[return-value]

    return (245, 245, 245), (20, 20, 20)


class CharImageRenderer:
    """
    Renders sequences of characters into `(L, 3, H, W)` image tensors normalized to `[-1, 1]`.

    For fast DataLoader throughput, each unique character inside a sequence is rasterized
    only once per sequence and indexed into the output sequence array (~5-6x speedup).
    """

    def __init__(
        self,
        img_size: int = 32,
        font_library: Optional[FontLibrary] = None,
        extra_font_dirs: Optional[Sequence[str]] = None,
        max_angle: float = 12.0,
        max_shift: int = 2,
        max_blur: float = 0.55,
        max_noise_std: float = 0.025,
    ) -> None:
        self.img_size = img_size
        self.font_library = font_library or FontLibrary(extra_font_dirs=extra_font_dirs)
        self.max_angle = max_angle
        self.max_shift = max_shift
        self.max_blur = max_blur
        self.max_noise_std = max_noise_std

        # Cache loaded PIL ImageFont objects per (font_path, font_size) inside each worker process
        self._font_cache: dict[Tuple[Optional[str], int], ImageFont.ImageFont] = {}
        self._metrics_cache: dict[Tuple[Optional[str], int], Tuple[int, int]] = {}

        # Precompute normalized [-0.5, 0.5] linear gradient ramp for optional bg shading
        ramp = np.linspace(-0.5, 0.5, img_size, dtype=np.float32)
        self._grad_grid = (0.5 * ramp[:, None] + 0.5 * ramp[None, :])[..., None]  # (H, W, 1)

    def _get_font(self, font_path: Optional[str], font_size: int) -> Tuple[ImageFont.ImageFont, int, int]:
        key = (font_path, font_size)
        if key not in self._font_cache:
            if font_path is None:
                font = ImageFont.load_default()
                ascent, descent = int(font_size * 0.8), int(font_size * 0.2)
            else:
                font = ImageFont.truetype(font_path, font_size)
                try:
                    ascent, descent = font.getmetrics()
                except Exception:
                    ascent, descent = int(font_size * 0.8), int(font_size * 0.2)
            self._font_cache[key] = font
            self._metrics_cache[key] = (ascent, descent)
        ascent, descent = self._metrics_cache[key]
        return self._font_cache[key], ascent, descent

    def sample_style(self, rng: np.random.Generator, for_eval: bool = False) -> SequenceStyle:
        """Samples a full sequence-level visual augmentation style."""
        font_idx = int(rng.integers(0, len(self.font_library)))
        font_path = self.font_library.font_paths[font_idx]
        font_name = self.font_library.font_names[font_idx]

        min_size = max(10, int(round(self.img_size * 0.56)))
        max_size = max(min_size + 1, int(round(self.img_size * 0.82)))
        font_size = int(rng.integers(min_size, max_size + 1))

        bg_color, fg_color = _sample_contrasting_colors(rng)

        if rng.random() < 0.45:
            bg_gradient = (0.0, 0.0, 0.0)
        else:
            bg_gradient = tuple(float(v) for v in rng.uniform(-22.0, 22.0, size=3))  # type: ignore[assignment]

        if rng.random() < 0.25 or self.max_angle <= 0:
            angle = 0.0
        else:
            angle = float(rng.uniform(-self.max_angle, self.max_angle))

        shift_x = int(rng.integers(-self.max_shift, self.max_shift + 1)) if self.max_shift > 0 else 0
        shift_y = int(rng.integers(-self.max_shift, self.max_shift + 1)) if self.max_shift > 0 else 0
        stroke_width = 1 if (self.img_size >= 24 and rng.random() < 0.22) else 0

        if rng.random() < 0.6 or self.max_blur <= 0:
            blur_radius = 0.0
        else:
            blur_radius = float(rng.uniform(0.2, self.max_blur))

        if for_eval or self.max_noise_std <= 0 or rng.random() < 0.5:
            noise_std = 0.0
        else:
            noise_std = float(rng.uniform(0.005, self.max_noise_std))

        return SequenceStyle(
            font_path=font_path,
            font_name=font_name,
            font_size=font_size,
            bg_color=bg_color,
            fg_color=fg_color,
            bg_gradient=bg_gradient,
            angle=angle,
            shift_x=shift_x,
            shift_y=shift_y,
            stroke_width=stroke_width,
            blur_radius=blur_radius,
            noise_std=noise_std,
        )

    def _make_background(self, style: SequenceStyle) -> Image.Image:
        bg = np.empty((self.img_size, self.img_size, 3), dtype=np.float32)
        bg[..., 0] = style.bg_color[0]
        bg[..., 1] = style.bg_color[1]
        bg[..., 2] = style.bg_color[2]
        if any(abs(g) > 1e-4 for g in style.bg_gradient):
            grad = np.array(style.bg_gradient, dtype=np.float32).reshape(1, 1, 3)
            bg = np.clip(bg + self._grad_grid * grad, 0.0, 255.0)
        return Image.fromarray(bg.astype(np.uint8), mode="RGB")

    def _render_single_char(
        self,
        ch: str,
        style: SequenceStyle,
        font: ImageFont.ImageFont,
        ascent: int,
        descent: int,
        base_bg: Image.Image,
    ) -> np.ndarray:
        """Renders one character into a (3, H, W) uint8 array."""
        img = base_bg.copy()
        if ch != " ":
            draw = ImageDraw.Draw(img)
            try:
                bbox = draw.textbbox((0, 0), ch, font=font, stroke_width=style.stroke_width)
                w = bbox[2] - bbox[0]
                x = (self.img_size - w) / 2.0 - bbox[0] + style.shift_x
            except Exception:
                x = self.img_size * 0.25 + style.shift_x

            # Preserve consistent typographic vertical baseline across characters
            # so punctuation like ',' vs '\'' and '-' vs '_' remain visually distinct!
            total_h = max(1, ascent + descent)
            y = (self.img_size - total_h) / 2.0 + style.shift_y

            draw.text(
                (x, y),
                ch,
                fill=style.fg_color,
                font=font,
                stroke_width=style.stroke_width,
                stroke_fill=style.fg_color,
            )

        if abs(style.angle) > 1e-3:
            img = img.rotate(
                style.angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=style.bg_color,
            )
        if style.blur_radius > 1e-3:
            img = img.filter(ImageFilter.GaussianBlur(radius=style.blur_radius))

        arr = np.asarray(img, dtype=np.uint8)  # (H, W, 3)
        return np.transpose(arr, (2, 0, 1))    # (3, H, W)

    def render_sequence(
        self,
        char_ids: Sequence[int] | np.ndarray,
        style: SequenceStyle,
        rng: Optional[np.random.Generator] = None,
        return_uint8: bool = False,
    ) -> torch.Tensor:
        """
        Renders a sequence of character IDs under a single `SequenceStyle`.

        Args:
            char_ids: Sequence/1D array of indices in [0, VOCAB_SIZE - 1].
            style: `SequenceStyle` applied uniformly to the sequence.
            rng: Optional numpy RNG for additive pixel noise when `style.noise_std > 0`.
            return_uint8: If True, returns uint8 tensor in [0, 255] (smaller IPC across
                DataLoader workers); otherwise float32 in [-1, 1].

        Returns:
            Tensor of shape `(L, 3, H, W)`.
        """
        ids_arr = np.asarray(char_ids, dtype=np.int64)
        unique_ids, inv_idx = np.unique(ids_arr, return_inverse=True)

        font, ascent, descent = self._get_font(style.font_path, style.font_size)
        base_bg = self._make_background(style)

        unique_tiles = np.empty((len(unique_ids), 3, self.img_size, self.img_size), dtype=np.uint8)
        for i, cid in enumerate(unique_ids.tolist()):
            ch = IDX_TO_CHAR[cid]
            unique_tiles[i] = self._render_single_char(ch, style, font, ascent, descent, base_bg)

        seq_tiles = unique_tiles[inv_idx]  # (L, 3, H, W) uint8
        if return_uint8:
            return torch.from_numpy(seq_tiles.copy())

        out = torch.from_numpy(seq_tiles.astype(np.float32)) / 127.5 - 1.0
        if style.noise_std > 0.0:
            if rng is not None:
                noise = torch.from_numpy(
                    rng.normal(0.0, style.noise_std, size=out.shape).astype(np.float32)
                )
            else:
                noise = torch.randn_like(out) * style.noise_std
            out = (out + noise).clamp(-1.0, 1.0)
        return out

    def render_text(
        self,
        text: str,
        style: SequenceStyle,
        normalize: bool = True,
        rng: Optional[np.random.Generator] = None,
        return_uint8: bool = False,
    ) -> Tuple[torch.Tensor, List[int]]:
        ids = text_to_ids(text, normalize=normalize)
        imgs = self.render_sequence(ids, style=style, rng=rng, return_uint8=return_uint8)
        return imgs, ids

    def render_codebook(self, style: SequenceStyle) -> torch.Tensor:
        """
        Renders all `VOCAB_SIZE` (95) printable ASCII characters in the exact same
        font & visual style (without pixel noise) for nearest-neighbor decoding at eval.

        Returns:
            Float32 tensor of shape `(VOCAB_SIZE, 3, H, W)` normalized to `[-1, 1]`.
        """
        clean_style = style.clean_copy()
        all_ids = np.arange(VOCAB_SIZE, dtype=np.int64)
        return self.render_sequence(all_ids, style=clean_style, return_uint8=False)


def normalize_image_batch(images: torch.Tensor) -> torch.Tensor:
    """
    Converts a uint8 `[0, 255]` or float `[-1, 1]` image tensor to float32 in `[-1, 1]`.
    """
    if images.dtype == torch.uint8:
        return images.float().div_(127.5).sub_(1.0)
    return images


def validate_batch_mult(batch_mult: int) -> None:
    """
    Validates that `batch_mult` is a power of 2 (1, 2, 4, 8, ...), so each batch
    covers all 95 characters and only scales by multiples of 2 (95, 190, 380, 760, ...).
    """
    if batch_mult < 1 or (batch_mult & (batch_mult - 1)) != 0:
        raise ValueError(
            f"batch_mult must be a power of 2 (1, 2, 4, 8, ...), got {batch_mult} "
            f"(effective batch = batch_mult * {VOCAB_SIZE} characters)."
        )


def _sample_contrasting_colors_tensor(
    n: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized GPU/CPU sampler of `n` high-contrast `(bg, fg)` RGB pairs in `[0, 1]`.
    Mixes light/pastel, dark/terminal, and vibrant high-contrast color themes.
    Returns `(bg, fg)` each of shape `(n, 3, 1, 1)`.
    """
    mode = torch.rand(n, device=device)

    bg_light = torch.empty(n, 3, device=device).uniform_(0.72, 1.0)
    fg_dark = torch.empty(n, 3, device=device).uniform_(0.0, 0.36)

    bg_dark = torch.empty(n, 3, device=device).uniform_(0.0, 0.28)
    fg_light = torch.empty(n, 3, device=device).uniform_(0.64, 1.0)

    bg_color = torch.rand(n, 3, device=device)
    fg_color = torch.rand(n, 3, device=device)
    lum_w = torch.tensor([0.299, 0.587, 0.114], device=device)
    lum_bg = (bg_color * lum_w).sum(dim=-1, keepdim=True)
    lum_fg = (fg_color * lum_w).sum(dim=-1, keepdim=True)
    low_contrast = (lum_bg - lum_fg).abs() < 0.35
    fg_pushed = torch.where(lum_bg > 0.5, fg_color * 0.32, 0.68 + fg_color * 0.32)
    fg_color = torch.where(low_contrast, fg_pushed, fg_color)

    is_light = (mode < 0.35).unsqueeze(-1)
    is_dark = ((mode >= 0.35) & (mode < 0.65)).unsqueeze(-1)

    bg = torch.where(is_light, bg_light, torch.where(is_dark, bg_dark, bg_color))
    fg = torch.where(is_light, fg_dark, torch.where(is_dark, fg_light, fg_color))
    return bg.view(n, 3, 1, 1), fg.view(n, 3, 1, 1)


class GlyphBank:
    """
    Pre-rasterized multi-font grayscale glyph bank for fast, 100% independent
    multi-view GPU/CPU character augmentation (used by LeJEPA ResNet-18 pretraining).

    Pre-renders all 95 printable ASCII characters across every discovered font and
    stroke width once at startup (~1s, ~10MB RAM), then composites completely independent
    per-tile fonts, bg/fg colors, directional gradients, affine transforms (rotation,
    scale, shift, shear), Gaussian blur, and pixel noise on the target device.
    """

    def __init__(
        self,
        img_size: int = 32,
        font_library: Optional[FontLibrary] = None,
        extra_font_dirs: Optional[Sequence[str]] = None,
        stroke_widths: Tuple[int, ...] = (0, 1),
        max_angle: float = 15.0,
        max_shift_px: float = 3.0,
        scale_range: Tuple[float, float] = (0.72, 1.12),
        max_shear_deg: float = 8.0,
        blur_prob: float = 0.25,
        max_noise_std: float = 0.03,
    ) -> None:
        self.img_size = img_size
        self.font_library = font_library or FontLibrary(extra_font_dirs=extra_font_dirs)
        self.stroke_widths = stroke_widths if img_size >= 24 else (0,)
        self.max_angle = max_angle
        self.max_shift_px = max_shift_px
        self.scale_range = scale_range
        self.max_shear_deg = max_shear_deg
        self.blur_prob = blur_prob
        self.max_noise_std = max_noise_std

        base_font_size = max(12, int(round(img_size * 0.72)))
        variants: List[np.ndarray] = []

        for font_path in self.font_library.font_paths:
            if font_path is None:
                font = ImageFont.load_default()
                ascent, descent = int(base_font_size * 0.8), int(base_font_size * 0.2)
            else:
                font = ImageFont.truetype(font_path, base_font_size)
                try:
                    ascent, descent = font.getmetrics()
                except Exception:
                    ascent, descent = int(base_font_size * 0.8), int(base_font_size * 0.2)

            total_h = max(1, ascent + descent)
            base_y = (img_size - total_h) / 2.0

            for sw in self.stroke_widths:
                bank = np.zeros((VOCAB_SIZE, img_size, img_size), dtype=np.uint8)
                for cid in range(VOCAB_SIZE):
                    ch = IDX_TO_CHAR[cid]
                    if ch == " ":
                        continue
                    im = Image.new("L", (img_size, img_size), 0)
                    dr = ImageDraw.Draw(im)
                    try:
                        bbox = dr.textbbox((0, 0), ch, font=font, stroke_width=sw)
                        w = bbox[2] - bbox[0]
                        x = (img_size - w) / 2.0 - bbox[0]
                    except Exception:
                        x = img_size * 0.25
                    dr.text(
                        (x, base_y),
                        ch,
                        fill=255,
                        font=font,
                        stroke_width=sw,
                        stroke_fill=255,
                    )
                    bank[cid] = np.asarray(im, dtype=np.uint8)
                variants.append(bank)

        self._masks_cpu = torch.from_numpy(np.stack(variants, axis=0))  # (V_var, 95, H, W) uint8
        self._masks_cache: dict[torch.device, torch.Tensor] = {}

        ramp = torch.linspace(-0.5, 0.5, img_size, dtype=torch.float32)
        self._grad_y_cpu = ramp.view(1, 1, img_size, 1).expand(1, 1, img_size, img_size).clone()
        self._grad_x_cpu = ramp.view(1, 1, 1, img_size).expand(1, 1, img_size, img_size).clone()
        blur_1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32)
        blur_2d = torch.outer(blur_1d, blur_1d)
        self._blur_kernel_cpu = blur_2d.view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    @property
    def num_variants(self) -> int:
        return int(self._masks_cpu.shape[0])

    def _masks_on(self, device: torch.device) -> torch.Tensor:
        if device not in self._masks_cache:
            self._masks_cache[device] = self._masks_cpu.to(device=device)
        return self._masks_cache[device]

    @torch.no_grad()
    def render_augmented(
        self,
        char_ids: torch.Tensor,
        device: torch.device,
        apply_noise: bool = True,
    ) -> torch.Tensor:
        """
        Renders `N` independently augmented RGB character tiles for `char_ids` of shape `(N,)`.
        Returns float32 tensor of shape `(N, 3, H, W)` in `[-1, 1]`.
        """
        N = int(char_ids.shape[0])
        H = self.img_size
        masks_bank = self._masks_on(device)
        cids = char_ids.to(device=device, dtype=torch.long)

        v_idx = torch.randint(0, self.num_variants, (N,), device=device)
        mask = masks_bank[v_idx, cids].float().div_(255.0).unsqueeze(1)  # (N, 1, H, W)

        s_lo, s_hi = self.scale_range
        scale = torch.empty(N, device=device).uniform_(s_lo, s_hi)
        inv_scale = 1.0 / scale

        angle_deg = torch.empty(N, device=device).uniform_(-self.max_angle, self.max_angle)
        upright = torch.rand(N, device=device) < 0.20
        angle_deg = torch.where(upright, torch.zeros_like(angle_deg), angle_deg)
        theta = angle_deg * (np.pi / 180.0)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        shear_deg = torch.empty(N, device=device).uniform_(-self.max_shear_deg, self.max_shear_deg)
        no_shear = torch.rand(N, device=device) < 0.50
        shear_deg = torch.where(no_shear, torch.zeros_like(shear_deg), shear_deg)
        shear = torch.tan(shear_deg * (np.pi / 180.0))

        max_shift_norm = 2.0 * self.max_shift_px / float(H)
        tx = torch.empty(N, device=device).uniform_(-max_shift_norm, max_shift_norm)
        ty = torch.empty(N, device=device).uniform_(-max_shift_norm, max_shift_norm)

        a11 = inv_scale * cos_t
        a12 = inv_scale * (-sin_t + cos_t * shear)
        a21 = inv_scale * sin_t
        a22 = inv_scale * (cos_t + sin_t * shear)
        affine = torch.stack(
            [
                torch.stack([a11, a12, tx], dim=-1),
                torch.stack([a21, a22, ty], dim=-1),
            ],
            dim=1,
        )

        grid = F.affine_grid(affine, size=(N, 1, H, H), align_corners=False)
        mask = F.grid_sample(
            mask, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).clamp_(0.0, 1.0)

        bg, fg = _sample_contrasting_colors_tensor(N, device=device)
        grad_x = self._grad_x_cpu.to(device=device)
        grad_y = self._grad_y_cpu.to(device=device)
        g_angle = torch.empty(N, 1, 1, 1, device=device).uniform_(0.0, 2.0 * np.pi)
        grad_dir = torch.cos(g_angle) * grad_x + torch.sin(g_angle) * grad_y
        grad_amp = torch.empty(N, 3, 1, 1, device=device).uniform_(-0.12, 0.12)
        use_grad = (torch.rand(N, 1, 1, 1, device=device) > 0.35).float()
        bg_img = (bg + use_grad * grad_amp * grad_dir).clamp_(0.0, 1.0)

        rgb = bg_img * (1.0 - mask) + fg * mask

        if self.blur_prob > 0.0:
            blur_k = self._blur_kernel_cpu.to(device=device)
            blurred = F.conv2d(rgb, blur_k, padding=1, groups=3)
            do_blur = (torch.rand(N, 1, 1, 1, device=device) < self.blur_prob).float()
            rgb = rgb * (1.0 - do_blur) + blurred * do_blur

        out = rgb.mul_(2.0).sub_(1.0)

        if apply_noise and self.max_noise_std > 0.0:
            noise_std = torch.empty(N, 1, 1, 1, device=device).uniform_(0.0, self.max_noise_std)
            use_noise = (torch.rand(N, 1, 1, 1, device=device) < 0.5).float()
            out = (out + torch.randn_like(out) * (noise_std * use_noise)).clamp_(-1.0, 1.0)

        return out

    @torch.no_grad()
    def sample_multiview_batch(
        self,
        batch_mult: int = 1,
        num_views: int = 4,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates a multi-view LeJEPA batch covering ALL 95 characters `batch_mult` times
        (`batch_mult` must be a power of 2: 1, 2, 4, 8, ...).

        Returns:
            views: `(batch_mult * 95, num_views, 3, H, W)` float32 tensor in `[-1, 1]`
            char_ids: `(batch_mult * 95,)` long tensor of character indices in `[0, 94]`
        """
        validate_batch_mult(batch_mult)
        base_ids = torch.arange(VOCAB_SIZE, device=device, dtype=torch.long)
        char_ids = base_ids.repeat(batch_mult)
        N = int(char_ids.shape[0])

        expanded_ids = char_ids.unsqueeze(1).expand(N, num_views).reshape(N * num_views)
        flat_imgs = self.render_augmented(expanded_ids, device=device, apply_noise=True)
        views = flat_imgs.view(N, num_views, 3, self.img_size, self.img_size)
        return views, char_ids

    @torch.no_grad()
    def sample_labeled_set(
        self,
        samples_per_char: int = 16,
        device: torch.device = torch.device("cpu"),
        apply_noise: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates a balanced labeled character dataset `(samples_per_char * 95, 3, H, W)`
        for linear probe training/evaluation.
        """
        base_ids = torch.arange(VOCAB_SIZE, device=device, dtype=torch.long)
        labels = base_ids.repeat(samples_per_char)
        images = self.render_augmented(labels, device=device, apply_noise=apply_noise)
        return images, labels
