"""
Streaming FineWeb-Edu character-image dataset and held-out planning evaluation collector
for the H-Net Visual World Model Planner.

Each sampled text sequence has a consistent sequence-level visual augmentation
(`SequenceStyle`: font, background color, text color, background gradient, font size,
rotation angle, baseline shift, stroke width, Gaussian blur) applied BEFORE each
character is converted into an RGB image tile.
"""

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from hnet.utils.char_render import (
    CharImageRenderer,
    FontLibrary,
    SequenceStyle,
    ids_to_text,
    normalize_text,
    text_to_ids,
)


_SYNTHETIC_PARAGRAPHS = [
    (
        "The solar system consists of the Sun and the objects that orbit it, either directly or indirectly. "
        "Of the objects that orbit the Sun directly, the largest are the eight planets, with the remainder "
        "being smaller objects, such as dwarf planets and small solar system bodies. Gravity holds the planets "
        "in elliptical orbits while sunlight drives climate and photosynthesis on Earth."
    ),
    (
        "In computer science, dynamic programming simplifies a complicated problem by breaking it down into "
        "simpler sub-problems in a recursive manner. When sub-problems overlap and optimal substructure holds, "
        "storing intermediate solutions reduces exponential search trees to polynomial time complexity."
    ),
    (
        "Photosynthesis is the biological process used by plants, algae, and certain bacteria to convert "
        "light energy into chemical energy stored in glucose molecules. Chlorophyll pigments inside chloroplasts "
        "absorb red and blue wavelengths of sunlight while reflecting green light."
    ),
    (
        "World models learn compact latent dynamics that predict future states conditioned on latent actions. "
        "By optimizing continuous action trajectories toward an encoded goal state, a visual sequence planner "
        "can bridge from an initial prompt to a desired target sequence across diverse fonts and styles."
    ),
    (
        "The Industrial Revolution marked a major turning point in human history, transitioning economies "
        "from hand production methods to steam-powered machinery, iron manufacturing, and mechanized factories. "
        "Railways and telegraphs dramatically accelerated transportation and communication across continents."
    ),
]


class FineWebEduCharImageDataset(IterableDataset):
    """
    Streams text from HuggingFaceFW/fineweb-edu, normalizes to printable ASCII, slices
    character sequences of length `seq_len`, applies a fresh sequence-level visual
    augmentation (`SequenceStyle`), and renders each character as an RGB image tile.

    Yields:
        (images_uint8, char_ids) where:
          - images_uint8: `uint8` Tensor of shape `(seq_len, 3, img_size, img_size)`
          - char_ids: `long` Tensor of shape `(seq_len,)` in `[0, 94]`
    """

    def __init__(
        self,
        seq_len: int = 128,
        img_size: int = 32,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: str = "sample-10BT",
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
        skip_docs: int = 64,
        seed: int = 42,
        shuffle_buffer: int = 1000,
        extra_font_dirs: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.img_size = img_size
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.rank = rank
        self.world_size = world_size
        self.skip_docs = skip_docs
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.extra_font_dirs = list(extra_font_dirs) if extra_font_dirs else None

    def _build_stream(self, epoch: int):
        from datasets import load_dataset

        ds = load_dataset(
            self.dataset_name,
            name=self.dataset_config,
            split=self.split,
            streaming=True,
        )
        if self.skip_docs > 0:
            ds = ds.skip(self.skip_docs)
        if self.shuffle_buffer > 0:
            ds = ds.shuffle(seed=self.seed + epoch, buffer_size=self.shuffle_buffer)
        return ds

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        # Build renderer inside each worker process so PIL font handles are worker-local
        renderer = CharImageRenderer(
            img_size=self.img_size,
            extra_font_dirs=self.extra_font_dirs,
        )
        rng = np.random.default_rng(self.seed + shard_id * 10007)

        buf: List[int] = []
        epoch = 0

        while True:
            ds = self._build_stream(epoch)
            for doc_idx, sample in enumerate(ds):
                if doc_idx % total_shards != shard_id:
                    continue
                text = sample.get("text", "")
                if not text:
                    continue
                ids = text_to_ids(text, normalize=True)
                if not ids:
                    continue
                if buf:
                    buf.append(0)  # space separator between documents
                buf.extend(ids)

                while len(buf) >= self.seq_len:
                    chunk = buf[: self.seq_len]
                    del buf[: self.seq_len]
                    style = renderer.sample_style(rng, for_eval=False)
                    imgs = renderer.render_sequence(chunk, style=style, return_uint8=True)
                    yield imgs, torch.tensor(chunk, dtype=torch.long)
            epoch += 1


class SyntheticCharImageDataset(IterableDataset):
    """Offline synthetic English character-image stream for unit/smoke tests without network."""

    def __init__(
        self,
        seq_len: int = 128,
        img_size: int = 32,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        extra_font_dirs: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.img_size = img_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.extra_font_dirs = list(extra_font_dirs) if extra_font_dirs else None

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        shard_id = self.rank * (worker_info.num_workers if worker_info is not None else 1) + worker_id

        renderer = CharImageRenderer(
            img_size=self.img_size,
            extra_font_dirs=self.extra_font_dirs,
        )
        rng = np.random.default_rng(self.seed + shard_id * 10007)
        buf: List[int] = []

        while True:
            idx = int(rng.integers(0, len(_SYNTHETIC_PARAGRAPHS)))
            ids = text_to_ids(_SYNTHETIC_PARAGRAPHS[idx] + " ", normalize=True)
            buf.extend(ids)
            while len(buf) >= self.seq_len:
                chunk = buf[: self.seq_len]
                del buf[: self.seq_len]
                style = renderer.sample_style(rng, for_eval=False)
                imgs = renderer.render_sequence(chunk, style=style, return_uint8=True)
                yield imgs, torch.tensor(chunk, dtype=torch.long)


@dataclass
class EvalPlanningBatch:
    """
    Held-out evaluation batch for gradient-based latent-action planning.
    For each sequence `i`:
      - `prompt`, `inter`, `goal`, and the 95-character `codebook` are ALL rendered
        in the exact same `styles[i]` (font, colors, scale, rotation, etc.).
    """

    prompt_images: torch.Tensor    # (B, P, 3, H, W) float32 in [-1, 1]
    inter_images: torch.Tensor     # (B, M, 3, H, W) float32 in [-1, 1]
    goal_images: torch.Tensor      # (B, G, 3, H, W) float32 in [-1, 1]
    full_images: torch.Tensor      # (B, P+M+G, 3, H, W) float32 in [-1, 1]
    full_char_ids: torch.Tensor    # (B, P+M+G) long
    codebook_images: torch.Tensor  # (B, 95, 3, H, W) float32 in [-1, 1]
    prompt_texts: List[str]
    inter_texts: List[str]
    goal_texts: List[str]
    styles: List[SequenceStyle]


def collect_eval_planning_batch(
    num_seqs: int = 8,
    prompt_len: int = 16,
    inter_len: int = 6,
    goal_len: int = 6,
    img_size: int = 32,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
    split: str = "train",
    synthetic: bool = False,
    seed: int = 1234,
    extra_font_dirs: Optional[Sequence[str]] = None,
    font_library: Optional[FontLibrary] = None,
) -> EvalPlanningBatch:
    """
    Collects `num_seqs` held-out text snippets (drawn from the beginning of the stream,
    disjoint from training via `skip_docs`), splits each into `(prompt, inter, goal)`,
    samples a diverse `SequenceStyle` per snippet, and renders prompt, intermediate,
    goal, and same-font 95-char codebooks.
    """
    total_len = prompt_len + inter_len + goal_len
    renderer = CharImageRenderer(
        img_size=img_size,
        font_library=font_library,
        extra_font_dirs=extra_font_dirs,
    )
    rng = np.random.default_rng(seed)

    id_seqs: List[List[int]] = []
    if synthetic:
        for i in range(num_seqs):
            text = _SYNTHETIC_PARAGRAPHS[i % len(_SYNTHETIC_PARAGRAPHS)]
            ids = text_to_ids(text, normalize=True)
            offset = (i * 19) % max(1, len(ids) - total_len)
            chunk = ids[offset : offset + total_len]
            if len(chunk) < total_len:
                chunk = chunk + [0] * (total_len - len(chunk))
            id_seqs.append(chunk)
    else:
        from datasets import load_dataset

        ds = load_dataset(
            dataset_name,
            name=dataset_config,
            split=split,
            streaming=True,
        )
        for sample in ds:
            text = sample.get("text", "")
            ids = text_to_ids(text, normalize=True)
            if len(ids) < total_len + 32:
                continue
            # Start cleanly near the start of a readable sentence/paragraph
            chunk = ids[:total_len]
            id_seqs.append(chunk)
            if len(id_seqs) >= num_seqs:
                break

    if len(id_seqs) < num_seqs:
        raise RuntimeError(
            f"Could only collect {len(id_seqs)} eval sequences of length {total_len} from {dataset_name}"
        )

    prompt_imgs_list = []
    inter_imgs_list = []
    goal_imgs_list = []
    full_imgs_list = []
    codebook_list = []
    prompt_texts: List[str] = []
    inter_texts: List[str] = []
    goal_texts: List[str] = []
    styles: List[SequenceStyle] = []

    for chunk in id_seqs:
        style = renderer.sample_style(rng, for_eval=True)
        full_img = renderer.render_sequence(chunk, style=style, return_uint8=False)
        cb_img = renderer.render_codebook(style)

        p_end = prompt_len
        m_end = prompt_len + inter_len

        prompt_imgs_list.append(full_img[:p_end])
        inter_imgs_list.append(full_img[p_end:m_end])
        goal_imgs_list.append(full_img[m_end:])
        full_imgs_list.append(full_img)
        codebook_list.append(cb_img)

        prompt_texts.append(ids_to_text(chunk[:p_end]))
        inter_texts.append(ids_to_text(chunk[p_end:m_end]))
        goal_texts.append(ids_to_text(chunk[m_end:]))
        styles.append(style)

    return EvalPlanningBatch(
        prompt_images=torch.stack(prompt_imgs_list, dim=0),
        inter_images=torch.stack(inter_imgs_list, dim=0),
        goal_images=torch.stack(goal_imgs_list, dim=0),
        full_images=torch.stack(full_imgs_list, dim=0),
        full_char_ids=torch.tensor(id_seqs, dtype=torch.long),
        codebook_images=torch.stack(codebook_list, dim=0),
        prompt_texts=prompt_texts,
        inter_texts=inter_texts,
        goal_texts=goal_texts,
        styles=styles,
    )
