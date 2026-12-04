"""Resumable disk cache keyed by dataset row, with chronological alignment."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import all as core
from .checkpoint_manager import atomic_file, sync_file, writer_lock


class KronosCache:
    def __init__(self, directory, dataset, *, seed, chunk_size=256):
        if chunk_size < 1:
            raise ValueError("kronos.chunk_size doit être positif.")
        self.directory = Path(directory)
        self.manifest = self.directory / "manifest.json"
        self.dataset = dataset
        self.chunk_size = chunk_size
        self.seed = seed
        self.start = int(dataset.premier_t)
        self.stop = int(dataset.fin)
        digest = hashlib.sha256()
        extent = slice(dataset.debut, dataset.fin)
        for values in (dataset.features, dataset.open_prices, dataset.close_prices):
            digest.update(np.ascontiguousarray(values[extent]))
        timestamps = dataset.timestamps.iloc[extent].astype("int64")
        digest.update(np.ascontiguousarray(timestamps.to_numpy(dtype="<i8")))
        self.identity = {
            "format": 1,
            "data_sha256": digest.hexdigest(),
            "first_index": self.start,
            "end_index_exclusive": self.stop,
            "first_timestamp": dataset.timestamps.iloc[self.start].isoformat(),
            "last_timestamp": dataset.timestamps.iloc[self.stop - 1].isoformat(),
            "chunk_size": chunk_size,
            "model": "NeoQuasar/Kronos-small",
            "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
            "seed": int(seed),
            "window": core.WINDOW,
        }
        self.completed = self._committed()
        self._read_chunk = lru_cache(maxsize=8)(self._read)

    def _committed(self):
        if not self.manifest.exists():
            return 0
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        if payload["identity"] != self.identity:
            raise ValueError(f"Cache incompatible avec le dataset ou la configuration : {self.directory}")
        completed = payload["completed"]
        if not 0 <= completed <= len(self.dataset):
            raise ValueError(f"Progression de cache invalide : {self.manifest}")
        return completed

    @property
    def complete(self):
        return self.completed == len(self.dataset)

    def require_complete(self):
        if not self.complete:
            raise ValueError(
                f"Cache incomplet dans {self.directory} ({self.completed}/{len(self.dataset)}). "
                "Reprendre avec --phase prepare --extract."
            )

    def _paths(self, chunk):
        return (
            self.directory / f"{chunk:06d}.latent.npy",
            self.directory / f"{chunk:06d}.scenarios.npy",
        )

    def _shapes(self, chunk):
        rows = min(len(self.dataset) - chunk * self.chunk_size, self.chunk_size)
        return (rows, core.LATENT_DIM), (rows, core.N_SCENARIOS, core.PRED_LEN, 6)

    def _read(self, chunk):
        arrays = tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in self._paths(chunk))
        if any(
            array.shape != shape or array.dtype != np.float32
            for array, shape in zip(arrays, self._shapes(chunk), strict=True)
        ):
            raise ValueError(f"Bloc Kronos invalide dans {self.directory} : {chunk}.")
        return arrays

    def _row(self, t):
        offset = int(t) - self.start
        if not 0 <= offset < self.completed:
            raise KeyError(f"Index {t} non disponible dans {self.directory}.")
        return divmod(offset, self.chunk_size)

    def __getitem__(self, t):
        chunk, row = self._row(t)
        latent, scenarios = self._read_chunk(chunk)
        return latent[row].copy(), scenarios[row].copy()

    def latent_at(self, t):
        chunk, row = self._row(t)
        latent, _ = self._read_chunk(chunk)
        return latent[row].copy()

    def close(self):
        self._read_chunk.cache_clear()

    def _commit(self, completed):
        with atomic_file(self.manifest, "w") as file:
            json.dump({"identity": self.identity, "completed": completed}, file, indent=2)
        self.completed = completed

    def extract(self, encoder, *, limit=None, commit_every=8, progress=None):
        """Compute at most limit new windows, retaining the last durable prefix."""
        if (limit is not None and limit < 1) or commit_every < 1:
            raise ValueError("La limite et la fréquence de sauvegarde doivent être positives.")
        device = torch.device(encoder.device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        self._read_chunk.cache_clear()
        with writer_lock(self.directory):
            self.completed = self._committed()
            goal = len(self.dataset) if limit is None else min(self.completed + limit, len(self.dataset))
            while self.completed < goal:
                chunk, row = divmod(self.completed, self.chunk_size)
                paths = self._paths(chunk)
                shapes = self._shapes(chunk)
                if row:
                    # Reopen only a previously committed block.
                    self._read(chunk)
                arrays = tuple(
                    np.lib.format.open_memmap(path, mode="r+" if row else "w+", dtype=np.float32, shape=shape)
                    for path, shape in zip(paths, shapes, strict=True)
                )
                block_end = min(goal, (chunk + 1) * self.chunk_size)
                for offset in range(self.completed, block_end):
                    sample = self.dataset[offset]
                    t = self.start + offset
                    if sample["t"] != t or sample["timestamps"].iloc[-1] != self.dataset.timestamps.iloc[t]:
                        raise ValueError(f"Fenêtre et horodatage désalignés à la ligne {t}.")
                    with torch.random.fork_rng(devices=devices):
                        torch.random.default_generator.manual_seed(self.seed + t)
                        if devices:
                            with torch.cuda.device(devices[0]):
                                torch.cuda.manual_seed(self.seed + t)
                        latent, scenarios = encoder.encode(sample["market"], sample["timestamps"])
                    local_row = offset % self.chunk_size
                    for array, value in zip(arrays, (latent, scenarios), strict=True):
                        value = np.asarray(value, dtype=np.float32)
                        if value.shape != array.shape[1:] or not np.isfinite(value).all():
                            raise ValueError(f"Sortie de Kronos invalide à la ligne {t}.")
                        array[local_row] = value
                    completed = offset + 1
                    if completed % commit_every == 0 or completed == block_end:
                        for array, path in zip(arrays, paths, strict=True):
                            array.flush()
                            sync_file(path)
                        self._commit(completed)
                if progress is not None:
                    progress(self.completed, len(self.dataset))
