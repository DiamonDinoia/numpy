from typing import Literal, TypedDict, type_check_only
from typing_extensions import disjoint_base

from numpy import uint32
from numpy._typing import NDArray, _ArrayLikeInt_co
from numpy.random.bit_generator import BitGenerator, SeedSequence

__all__ = ["ChaCha"]

@type_check_only
class _ChaChaInternal(TypedDict):
    key: NDArray[uint32]
    counter: int
    nonce: int
    block_pos: int

@type_check_only
class _ChaChaState(TypedDict):
    bit_generator: str
    state: _ChaChaInternal
    rounds: int
    has_uint32: int
    uinteger: int

@disjoint_base
class ChaCha(BitGenerator):
    def __init__(
        self,
        seed: _ArrayLikeInt_co | SeedSequence | None = ...,
        *,
        rounds: Literal[8, 12, 20] = ...,
    ) -> None: ...
    @property
    def rounds(self) -> int: ...
    @property  # type: ignore[override]
    def state(self) -> _ChaChaState: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _ChaChaState) -> None: ...
