from typing import TypedDict, type_check_only
from typing_extensions import disjoint_base

from numpy import uint32, uint64
from numpy._typing import _ArrayLikeInt_co
from numpy.random.bit_generator import BitGenerator, SeedSequence
from numpy.typing import NDArray

__all__ = ["Philox", "Philox2x32", "Philox2x64", "Philox4x32"]

@type_check_only
class _PhiloxInternal(TypedDict):
    counter: NDArray[uint64]
    key: NDArray[uint64]

@type_check_only
class _PhiloxState(TypedDict):
    bit_generator: str
    state: _PhiloxInternal
    buffer: NDArray[uint64]
    buffer_pos: int
    has_uint32: int
    uinteger: int

@disjoint_base
class Philox(BitGenerator):
    def __init__(
        self,
        seed: _ArrayLikeInt_co | SeedSequence | None = ...,
        counter: _ArrayLikeInt_co | None = ...,
        key: _ArrayLikeInt_co | None = ...,
    ) -> None: ...
    @property  # type: ignore[override]
    def state(self) -> _PhiloxState: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _PhiloxState) -> None: ...
    def jumped(self, jumps: int = 1) -> Philox: ...
    def advance(self, delta: int) -> Philox: ...

@type_check_only
class _Philox32Internal(TypedDict):
    counter: NDArray[uint32]
    key: NDArray[uint32]

@type_check_only
class _Philox32State(TypedDict):
    bit_generator: str
    state: _Philox32Internal
    buffer: NDArray[uint64]
    buffer_pos: int
    has_uint32: int
    uinteger: int

@disjoint_base
class Philox4x32(BitGenerator):
    def __init__(
        self,
        seed: _ArrayLikeInt_co | SeedSequence | None = ...,
        counter: _ArrayLikeInt_co | None = ...,
        key: _ArrayLikeInt_co | None = ...,
    ) -> None: ...
    @property  # type: ignore[override]
    def state(self) -> _Philox32State: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _Philox32State) -> None: ...
    def jumped(self, jumps: int = 1) -> Philox4x32: ...
    def advance(self, delta: int) -> Philox4x32: ...

@disjoint_base
class Philox2x32(BitGenerator):
    def __init__(
        self,
        seed: _ArrayLikeInt_co | SeedSequence | None = ...,
        counter: _ArrayLikeInt_co | None = ...,
        key: _ArrayLikeInt_co | None = ...,
    ) -> None: ...
    @property  # type: ignore[override]
    def state(self) -> _Philox32State: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _Philox32State) -> None: ...
    def jumped(self, jumps: int = 1) -> Philox2x32: ...
    def advance(self, delta: int) -> Philox2x32: ...

@disjoint_base
class Philox2x64(BitGenerator):
    def __init__(
        self,
        seed: _ArrayLikeInt_co | SeedSequence | None = ...,
        counter: _ArrayLikeInt_co | None = ...,
        key: _ArrayLikeInt_co | None = ...,
    ) -> None: ...
    @property  # type: ignore[override]
    def state(self) -> _PhiloxState: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _PhiloxState) -> None: ...
    def jumped(self, jumps: int = 1) -> Philox2x64: ...
    def advance(self, delta: int) -> Philox2x64: ...
