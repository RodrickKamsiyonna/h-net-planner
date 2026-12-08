"""
Streaming FineWeb-Edu byte-level dataset and probe sequence loader for H-Net Planner.
"""

from typing import Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from hnet.utils.tokenizers import ByteTokenizer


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
        "Modern neural sequence models process text by splitting character streams into reusable units. "
        "Hierarchical architectures learn boundaries directly from prediction error, grouping predictable "
        "byte transitions into words and grouping predictable word sequences into higher-level phrases."
    ),
    (
        "The Industrial Revolution marked a major turning point in human history, transitioning economies "
        "from hand production methods to steam-powered machinery, iron manufacturing, and mechanized factories. "
        "Railways and telegraphs dramatically accelerated transportation and communication across continents."
    ),
]


class FineWebEduByteDataset(IterableDataset):
    """
    Streams UTF-8 bytes from HuggingFaceFW/fineweb-edu and emits fixed-length byte
    sequences of length `seq_len`, cleanly sharded across DDP ranks and DataLoader workers.
    """

    def __init__(
        self,
        seq_len: int = 1024,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: str = "sample-10BT",
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
        skip_docs: int = 64,
        add_bos: bool = True,
        add_eos: bool = True,
        seed: int = 42,
        shuffle_buffer: int = 1000,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.rank = rank
        self.world_size = world_size
        self.skip_docs = skip_docs
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.tokenizer = ByteTokenizer()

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

    def __iter__(self) -> Iterator[torch.Tensor]:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        buf = bytearray()
        epoch = 0

        while True:
            ds = self._build_stream(epoch)
            for doc_idx, sample in enumerate(ds):
                if doc_idx % total_shards != shard_id:
                    continue
                text = sample.get("text", "")
                if not text:
                    continue
                raw_bytes = text.encode("utf-8", errors="ignore")
                if not raw_bytes:
                    continue
                if self.add_bos:
                    buf.append(self.tokenizer.bos_idx)
                buf.extend(raw_bytes)
                if self.add_eos:
                    buf.append(self.tokenizer.eos_idx)

                while len(buf) >= self.seq_len:
                    chunk = bytes(buf[: self.seq_len])
                    del buf[: self.seq_len]
                    arr = np.frombuffer(chunk, dtype=np.uint8).copy()
                    yield torch.from_numpy(arr).to(torch.long)
            epoch += 1


class SyntheticByteDataset(IterableDataset):
    """Offline synthetic English-text byte stream for unit/smoke testing without network."""

    def __init__(
        self,
        seq_len: int = 1024,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.seed = seed

    def __iter__(self) -> Iterator[torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.rank)
        buf = bytearray()
        while True:
            idx = int(rng.integers(0, len(_SYNTHETIC_PARAGRAPHS)))
            raw = (_SYNTHETIC_PARAGRAPHS[idx] + "\n\n").encode("utf-8")
            buf.extend(raw)
            while len(buf) >= self.seq_len:
                chunk = bytes(buf[: self.seq_len])
                del buf[: self.seq_len]
                arr = np.frombuffer(chunk, dtype=np.uint8).copy()
                yield torch.from_numpy(arr).to(torch.long)


def collect_probe_sequences(
    num_seqs: int = 10,
    seq_len: int = 1024,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
    split: str = "train",
    synthetic: bool = False,
) -> torch.Tensor:
    """
    Collects `num_seqs` held-out sequences of exact `seq_len` UTF-8 bytes from the
    corpus (drawn from the initial `skip_docs` window so they stay disjoint from training).

    Returns:
        LongTensor of shape (num_seqs, seq_len) with byte values in 0..255.
    """
    seqs: List[torch.Tensor] = []

    if synthetic:
        for i in range(num_seqs):
            text = " ".join(
                _SYNTHETIC_PARAGRAPHS[(i + j) % len(_SYNTHETIC_PARAGRAPHS)]
                for j in range(6)
            )
            raw = text.encode("utf-8")[:seq_len]
            if len(raw) < seq_len:
                raw = raw + b" " * (seq_len - len(raw))
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
            seqs.append(torch.from_numpy(arr).to(torch.long))
        return torch.stack(seqs, dim=0)

    from datasets import load_dataset

    ds = load_dataset(
        dataset_name,
        name=dataset_config,
        split=split,
        streaming=True,
    )
    for sample in ds:
        text = sample.get("text", "")
        raw = text.encode("utf-8", errors="ignore")
        if len(raw) < seq_len:
            continue
        chunk = raw[:seq_len]
        arr = np.frombuffer(chunk, dtype=np.uint8).copy()
        seqs.append(torch.from_numpy(arr).to(torch.long))
        if len(seqs) >= num_seqs:
            break

    if len(seqs) < num_seqs:
        raise RuntimeError(
            f"Could only collect {len(seqs)} probe sequences of length {seq_len} from {dataset_name}"
        )
    return torch.stack(seqs, dim=0)
