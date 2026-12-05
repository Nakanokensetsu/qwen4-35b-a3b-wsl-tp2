"""Read the trellis half of a Qwen4 S model directory (FORMAT.md)."""

import json
from functools import cache
from pathlib import Path

import torch
from safetensors import safe_open


def tape_bytes(cols: int, bits: int) -> int:
    return (16 + (cols // 2 - 1) * bits + 7) // 8


class Package:
    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        index = json.loads((self.directory / "trellis.safetensors.index.json").read_text())
        self.files = {name: str(self.directory / file) for name, file in index["weight_map"].items()}
        self.shapes: dict[str, tuple[int, int, int]] = {}
        for file in sorted(set(self.files.values())):
            with safe_open(file, "pt") as handle:
                self.shapes |= {name: tuple(shape) for name, shape in json.loads(handle.metadata()["shapes"]).items()}

    def tensor(self, name: str) -> torch.Tensor:
        with safe_open(self.files[name], "pt") as handle:
            return handle.get_tensor(name)

    def matrix(self, name: str) -> "Matrix":
        experts, rows, cols = self.shapes[name]
        bits = self.tensor(f"{name}.bits").tolist()
        scales = self.tensor(f"{name}.scales")
        tapes = self.tensor(f"{name}.trellis")
        sizes = [rows * tape_bytes(cols, b) for b in bits]
        assert tapes.numel() == sum(sizes) and scales.shape == (experts, rows), name
        offsets = [0]
        for size in sizes[:-1]:
            offsets.append(offsets[-1] + size)
        return Matrix(name, experts, rows, cols, bits, offsets, tapes, scales)

    def rotation(self, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(signs [cols], Q [m, m]) of R = kron(H_{cols / m}, Q)."""
        return self.tensor(f"rotation.signs.{cols}"), self.tensor(f"rotation.q.{cols}")


class Matrix:
    """One stored matrix (E = 1) or expert stack: CPU tensors as stored."""

    def __init__(self, name, experts, rows, cols, bits, offsets, tapes, scales) -> None:
        self.name, self.experts, self.rows, self.cols = name, experts, rows, cols
        self.bits, self.offsets = bits, offsets  # per expert: T and byte offset of its first row
        self.tapes, self.scales = tapes, scales


@cache
def open_package(directory: str) -> Package:
    return Package(directory)
