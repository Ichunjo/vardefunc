from __future__ import annotations

import threading
from collections import OrderedDict, UserDict
from collections.abc import ItemsView, Iterator, KeysView, Sequence, ValuesView
from fractions import Fraction
from os import PathLike
from typing import Any, Self, overload, override

import numpy as np
from jetpytools import StrictRange
from numpy.typing import NDArray
from pytimeconv import Convert
from vapoursynth import VideoNode

type Range = StrictRange
type RangeN = tuple[int | None, int | None]
type Trim = RangeN

__all__ = ["DuplicateFrame"]

# Some outputs
Output = VideoNode | list[VideoNode] | tuple[int, VideoNode] | tuple[int, list[VideoNode]]
# Operator Input
OpInput = (
    VideoNode
    | list[VideoNode]
    | tuple[VideoNode, ...]
    | tuple[list[VideoNode], ...]
    | dict[str, VideoNode]
    | dict[str, list[VideoNode]]
)

# Any Numpy integrer
AnyInt = np.int8 | np.int16 | np.int32 | np.uint8 | np.uint16 | np.uint32

AnyPath = PathLike[str] | str


class VNumpy:
    @staticmethod
    def array(obj: NDArray[AnyInt] | Sequence[Any], **kwargs: Any) -> NDArray[AnyInt]:
        return np.array(obj, **kwargs)

    @classmethod
    def zip_arrays(cls, *arrays: NDArray[AnyInt]) -> NDArray[AnyInt]:
        return np.c_[*arrays]


class DuplicateFrame(int):
    """Class depicting a duplicate frame"""

    dup: int

    def __new__(cls, x: int, /, dup: int = 1) -> Self:
        df = super().__new__(cls, x)
        df.dup = dup
        return df

    def to_samples(self, ref_fps: Fraction, sample_rate: int) -> DuplicateFrame:
        return DuplicateFrame(Convert.f2samples(int(self), ref_fps, sample_rate), dup=self.dup)

    def __repr__(self) -> str:
        return f"<DuplicateFrame object: 'x:{super().__repr__()}, dup:{self.dup}'>"

    def __str__(self) -> str:
        return f"{super().__str__()} * {self.dup}"

    @override
    def __add__(self, x: int) -> DuplicateFrame:
        return DuplicateFrame(self, dup=self.dup + x)

    @override
    def __sub__(self, x: int) -> DuplicateFrame:
        return DuplicateFrame(self, dup=self.dup - x)

    @override
    def __mul__(self, x: int) -> DuplicateFrame:
        return DuplicateFrame(self, dup=self.dup * x)

    @override
    def __floordiv__(self, x: int) -> DuplicateFrame:
        return DuplicateFrame(self, dup=self.dup // x)


class LRUCache[K, V](UserDict[K, V]):
    # pyrefly: ignore[bad-override-mutable-attribute]
    data: OrderedDict[K, V]

    def __init__(self, cache_size: int = 10) -> None:
        super().__init__()
        self.data = OrderedDict[K, V]()
        self.cache_size = cache_size
        self.lock = threading.RLock()

    @override
    def __getitem__(self, key: K) -> V:
        with self.lock:
            val = self.data[key]
            self.data.move_to_end(key)
            return val

    @override
    def __setitem__(self, key: K, item: V) -> None:
        with self.lock:
            self.data[key] = item
            self.data.move_to_end(key)
            while len(self.data) > self.cache_size:
                self.data.popitem(last=False)

    @override
    def __delitem__(self, key: K) -> None:
        with self.lock:
            del self.data[key]

    @overload
    def get(self, key: K, default: None = None) -> V | None: ...
    @overload
    def get(self, key: K, default: V) -> V: ...
    @overload
    def get[T](self, key: K, default: T) -> V | T: ...
    @override
    def get(self, key: K, default: object = None) -> object:
        with self.lock:
            try:
                return self[key]
            except KeyError:
                return default

    @override
    def __iter__(self) -> Iterator[K]:
        with self.lock:
            return iter(self.data.copy())

    def __reversed__(self) -> Iterator[K]:
        with self.lock:
            return reversed(self.data.copy())

    @override
    def keys(self) -> KeysView[K]:
        with self.lock:
            return self.data.copy().keys()

    @override
    def values(self) -> ValuesView[V]:
        with self.lock:
            return self.data.copy().values()

    @override
    def items(self) -> ItemsView[K, V]:
        with self.lock:
            return self.data.copy().items()

    @override
    def clear(self) -> None:
        with self.lock:
            self.data.clear()
