#cython: binding=True

import operator

import numpy as np
cimport numpy as np

from libc.stdint cimport uint32_t, uint64_t
from ._common cimport int_to_array, wrap_int
from numpy.random cimport BitGenerator, bitgen_t

__all__ = ['Philox', 'Philox4x32', 'Philox2x32', 'Philox2x64']

np.import_array()

cdef extern from 'src/philox/philox.h':
    ctypedef struct npy_philox:
        pass

    npy_philox *npy_philox_new(int number, int width)
    void npy_philox_free(npy_philox *p)
    void npy_philox_bitgen(npy_philox *p, bitgen_t *bitgen)
    void npy_philox_get_state(const npy_philox *p, uint64_t *ctr, uint64_t *key,
                              uint64_t *buffer, int *buffer_pos,
                              int *has_uint32, uint32_t *uinteger)
    void npy_philox_set_state(npy_philox *p, const uint64_t *ctr,
                              const uint64_t *key, const uint64_t *buffer,
                              int buffer_pos, int has_uint32, uint32_t uinteger)


cdef class _PhiloxBase(BitGenerator):
    """
    Philox-NxW-10 on the simdrng SIMD kernels; the subclasses fix N and W.

    The state is a counter of N words and a key of N/2 words, each W bits.
    The counter goes up by 1 for each block of N*W/64 64-bit values.
    """
    cdef npy_philox *rng_state
    cdef int number
    cdef int width

    def __dealloc__(self):
        npy_philox_free(self.rng_state)

    cdef _setup(self, seed, counter, key, int number, int width):
        if seed is not None and key is not None:
            raise ValueError('seed and key cannot be both used')
        BitGenerator.__init__(self, seed)
        npy_philox_free(self.rng_state)
        self.rng_state = npy_philox_new(number, width)
        if self.rng_state == NULL:
            raise MemoryError
        self.number = number
        self.width = width
        npy_philox_bitgen(self.rng_state, &self._bitgen)
        word = np.uint64 if width == 64 else np.uint32
        if key is not None:
            key = int_to_array(key, 'key', number // 2 * width, width)
        else:
            key = self._seed_seq.generate_state(number // 2, word)
        counter = 0 if counter is None else counter
        counter = int_to_array(counter, 'counter', number * width, width)
        self._set_state(counter, key, 0, self._block_values(), 0, 0)

    cdef int _block_values(self):
        return self.number * self.width // 64

    cdef _set_state(self, counter, key, buffer, int buffer_pos,
                    int has_uint32, uint32_t uinteger):
        cdef np.ndarray ctr_a = np.zeros(4, dtype=np.uint64)
        cdef np.ndarray key_a = np.zeros(2, dtype=np.uint64)
        cdef np.ndarray buffer_a = np.zeros(4, dtype=np.uint64)
        ctr_a[:self.number] = counter
        key_a[:self.number // 2] = key
        buffer_a[:self._block_values()] = buffer
        with self.lock:
            npy_philox_set_state(self.rng_state, <uint64_t *> ctr_a.data,
                                 <uint64_t *> key_a.data,
                                 <uint64_t *> buffer_a.data, buffer_pos,
                                 has_uint32, uinteger)

    @property
    def state(self):
        """
        Get or set the PRNG state

        Returns
        -------
        state : dict
            Dictionary containing the information required to describe the
            state of the PRNG. The returned dictionary is a new object, not a
            view of the generator's internal state: later changes to the
            generator do not affect it, and modifying it does not affect the
            generator, so it can be stored and passed back to the setter
            without copying.
        """
        cdef np.ndarray ctr = np.empty(4, dtype=np.uint64)
        cdef np.ndarray key = np.empty(2, dtype=np.uint64)
        cdef np.ndarray buffer = np.empty(4, dtype=np.uint64)
        cdef int buffer_pos, has_uint32
        cdef uint32_t uinteger
        with self.lock:
            npy_philox_get_state(self.rng_state, <uint64_t *> ctr.data,
                                 <uint64_t *> key.data,
                                 <uint64_t *> buffer.data, &buffer_pos,
                                 &has_uint32, &uinteger)
        word = np.uint64 if self.width == 64 else np.uint32
        state = {'counter': ctr[:self.number].astype(word),
                 'key': key[:self.number // 2].astype(word)}
        return {'bit_generator': self.__class__.__name__,
                'state': state,
                'buffer': buffer[:self._block_values()].copy(),
                'buffer_pos': buffer_pos,
                'has_uint32': has_uint32,
                'uinteger': uinteger}

    @state.setter
    def state(self, value):
        if not isinstance(value, dict):
            raise TypeError('state must be a dict')
        bitgen = value.get('bit_generator', '')
        if bitgen != self.__class__.__name__:
            raise ValueError(f'state must be for a {self.__class__.__name__} PRNG')
        buffer_pos = operator.index(value['buffer_pos'])
        if buffer_pos < 1 or buffer_pos > self._block_values():
            raise ValueError(f'buffer_pos must be between 1 and {self._block_values()}')
        self._set_state(value['state']['counter'], value['state']['key'],
                        value['buffer'], buffer_pos,
                        value['has_uint32'], value['uinteger'])

    cdef jump_inplace(self, iter):
        """
        Jump state in-place

        Not part of public API

        Parameters
        ----------
        iter : integer, positive
            Number of times to jump the state of the rng.
        """
        self.advance(iter * int(2 ** (self.number * self.width // 2)))

    def jumped(self, jumps=1):
        """
        jumped(jumps=1)

        Returns a new bit generator with the state jumped

        The state of the returned bit generator is jumped as-if
        (2**(N*W/2)) * jumps random numbers have been generated.

        Parameters
        ----------
        jumps : integer, positive
            Number of times to jump the state of the bit generator returned

        Returns
        -------
        bit_generator : same class as self
            New instance of generator jumped iter times
        """
        cdef _PhiloxBase bit_generator

        bit_generator = self.__class__()
        bit_generator.state = self.state
        bit_generator.jump_inplace(jumps)

        return bit_generator

    def advance(self, delta):
        """
        advance(delta)

        Advance the underlying RNG as-if delta draws have occurred.

        Parameters
        ----------
        delta : integer, positive
            Number of draws to advance the RNG. Must be less than the
            size state variable in the underlying RNG.

        Returns
        -------
        self : Philox
            RNG advanced delta steps

        Notes
        -----
        Advancing an RNG updates the underlying RNG state as-if a given
        number of calls to the underlying RNG have been made. In general
        there is not a one-to-one relationship between the number output
        random values from a particular distribution and the number of
        draws from the core RNG.  This occurs for two reasons:

        * The random values are simulated using a rejection-based method
          and so, on average, more than one value from the underlying
          RNG is required to generate a single draw.
        * The number of bits required to generate a simulated value
          differs from the number of bits generated by the underlying
          RNG.  For example, two 16-bit integer values can be simulated
          from a single draw of a 32-bit RNG.

        Advancing the RNG state resets any pre-computed random numbers.
        This is required to ensure exact reproducibility.
        """
        cdef np.ndarray ctr = np.empty(4, dtype=np.uint64)
        cdef np.ndarray key = np.empty(2, dtype=np.uint64)
        cdef np.ndarray buffer = np.empty(4, dtype=np.uint64)
        cdef int buffer_pos, has_uint32
        cdef uint32_t uinteger
        bits = self.number * self.width
        delta = wrap_int(delta, bits)
        with self.lock:
            npy_philox_get_state(self.rng_state, <uint64_t *> ctr.data,
                                 <uint64_t *> key.data,
                                 <uint64_t *> buffer.data, &buffer_pos,
                                 &has_uint32, &uinteger)
            counter = sum(int(ctr[i]) << (self.width * i)
                          for i in range(self.number))
            counter = wrap_int(counter + delta, bits)
            counter = int_to_array(counter, 'counter', bits, self.width)
            # Advancing drops the buffered values, as numpy's Philox always did.
            self._set_state(counter, key[:self.number // 2], 0,
                            self._block_values(), 0, 0)
        return self


cdef class Philox(_PhiloxBase):
    # the first line is used to populate `__text_signature__`
    """Philox(seed=None, counter=None, key=None)\n--

    Container for the Philox (4x64) pseudo-random number generator.

    Parameters
    ----------
    seed : {None, int, array_like[ints], SeedSequence}, optional
        A seed to initialize the `BitGenerator`. If None, then fresh,
        unpredictable entropy will be pulled from the OS. If an ``int`` or
        ``array_like[ints]`` is passed, then it will be passed to
        `SeedSequence` to derive the initial `BitGenerator` state. One may also
        pass in a `SeedSequence` instance.
    counter : {None, int, array_like}, optional
        Counter to use in the Philox state. Can be either
        a Python int (long in 2.x) in [0, 2**256) or a 4-element uint64 array.
        If not provided, the RNG is initialized at 0.
    key : {None, int, array_like}, optional
        Key to use in the Philox state.  Unlike ``seed``, the value in key is
        directly set. Can be either a Python int in [0, 2**128) or a 2-element
        uint64 array. `key` and ``seed`` cannot both be used.

    Attributes
    ----------
    lock: threading.Lock
        Lock instance that is shared so that the same bit git generator can
        be used in multiple Generators without corrupting the state. Code that
        generates values from a bit generator should hold the bit generator's
        lock.

    Notes
    -----
    Philox is a 64-bit PRNG that uses a counter-based design based on weaker
    (and faster) versions of cryptographic functions [1]_. Instances using
    different values of the key produce independent sequences.  Philox has a
    period of :math:`2^{256} - 1` and supports arbitrary advancing and jumping
    the sequence in increments of :math:`2^{128}`. These features allow
    multiple non-overlapping sequences to be generated.

    `Philox` provides a capsule containing function pointers that produce
    doubles, and unsigned 32 and 64- bit integers. These are not
    directly consumable in Python and must be consumed by a `Generator`
    or similar object that supports low-level access.

    **State and Seeding**

    The `Philox` state vector consists of a 256-bit value encoded as
    a 4-element uint64 array and a 128-bit value encoded as a 2-element uint64
    array. The former is a counter which is incremented by 1 for every 4 64-bit
    randoms produced. The second is a key which determined the sequence
    produced. Using different keys produces independent sequences.

    The input ``seed`` is processed by `SeedSequence` to generate the key. The
    counter is set to 0.

    Alternately, one can omit the ``seed`` parameter and set the ``key`` and
    ``counter`` directly.

    **Parallel Features**

    The preferred way to use a BitGenerator in parallel applications is to use
    the `SeedSequence.spawn` method to obtain entropy values, and to use these
    to generate new BitGenerators:

    >>> from numpy.random import Generator, Philox, SeedSequence
    >>> sg = SeedSequence(1234)
    >>> rg = [Generator(Philox(s)) for s in sg.spawn(10)]

    `Philox` can be used in parallel applications by calling the :meth:`jumped`
    method to advance the state as-if :math:`2^{128}` random numbers have
    been generated. Alternatively, :meth:`advance` can be used to advance the
    counter for any positive step in [0, 2**256). When using :meth:`jumped`, all
    generators should be chained to ensure that the segments come from the same
    sequence.

    >>> from numpy.random import Generator, Philox
    >>> bit_generator = Philox(1234)
    >>> rg = []
    >>> for _ in range(10):
    ...    rg.append(Generator(bit_generator))
    ...    bit_generator = bit_generator.jumped()

    Alternatively, `Philox` can be used in parallel applications by using
    a sequence of distinct keys where each instance uses different key.

    >>> key = 2**96 + 2**33 + 2**17 + 2**9
    >>> rg = [Generator(Philox(key=key+i)) for i in range(10)]

    **Compatibility Guarantee**

    `Philox` makes a guarantee that a fixed ``seed`` will always produce
    the same random integer stream.

    Examples
    --------
    >>> from numpy.random import Generator, Philox
    >>> rg = Generator(Philox(1234))
    >>> rg.standard_normal()
    0.123  # random

    References
    ----------
    .. [1] John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw,
           "Parallel Random Numbers: As Easy as 1, 2, 3," Proceedings of
           the International Conference for High Performance Computing,
           Networking, Storage and Analysis (SC11), New York, NY: ACM, 2011.
    """

    def __init__(self, seed=None, counter=None, key=None):
        self._setup(seed, counter, key, 4, 64)


cdef class Philox4x32(_PhiloxBase):
    # the first line is used to populate `__text_signature__`
    """Philox4x32(seed=None, counter=None, key=None)\n--

    BitGenerator for Philox4x32-10: four 32-bit counter words, a 64-bit key.

    Same interface as `Philox`. `jumped` advances the counter by
    :math:`2^{64}` blocks. A fixed ``seed`` always produces the same stream.
    """
    def __init__(self, seed=None, counter=None, key=None):
        self._setup(seed, counter, key, 4, 32)


cdef class Philox2x32(_PhiloxBase):
    # the first line is used to populate `__text_signature__`
    """Philox2x32(seed=None, counter=None, key=None)\n--

    BitGenerator for Philox2x32-10: two 32-bit counter words, a 32-bit key.

    Same interface as `Philox`. The 64-bit counter gives a period of
    :math:`2^{64}` values. `jumped` advances the counter by :math:`2^{32}`
    blocks. A fixed ``seed`` always produces the same stream.
    """
    def __init__(self, seed=None, counter=None, key=None):
        self._setup(seed, counter, key, 2, 32)


cdef class Philox2x64(_PhiloxBase):
    # the first line is used to populate `__text_signature__`
    """Philox2x64(seed=None, counter=None, key=None)\n--

    BitGenerator for Philox2x64-10: two 64-bit counter words, a 64-bit key.

    Same interface as `Philox`. `jumped` advances the counter by
    :math:`2^{64}` blocks. A fixed ``seed`` always produces the same stream.
    """
    def __init__(self, seed=None, counter=None, key=None):
        self._setup(seed, counter, key, 2, 64)
