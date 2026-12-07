from typing import TypedDict, type_check_only
from typing_extensions import disjoint_base

from numpy import uint64
from numpy._typing import NDArray, _ArrayLikeInt_co
from numpy.random.bit_generator import BitGenerator, SeedSequence

__all__ = ["Xoshiro256"]

@type_check_only
class _Xoshiro256Internal(TypedDict):
    s: NDArray[uint64]

@type_check_only
class _Xoshiro256State(TypedDict):
    bit_generator: str
    state: _Xoshiro256Internal
    buffer: NDArray[uint64]
    buffer_pos: int
    has_uint32: int
    uinteger: int

@disjoint_base
class Xoshiro256(BitGenerator):
    def __init__(self, seed: _ArrayLikeInt_co | SeedSequence | None = ...) -> None: ...
    @property  # type: ignore[override]
    def state(self) -> _Xoshiro256State: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _Xoshiro256State) -> None: ...
