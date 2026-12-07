#cython: binding=True

import operator

import numpy as np
cimport numpy as np

from libc.stdint cimport uint32_t, uint64_t
from numpy.random cimport BitGenerator, bitgen_t

__all__ = ['Xoshiro256']

np.import_array()

cdef extern from 'src/xoshiro256/xoshiro256.h':
    ctypedef struct npy_xoshiro256:
        pass

    int NPY_XOSHIRO256_LANES
    int NPY_XOSHIRO256_BUFFER
    npy_xoshiro256 *npy_xoshiro256_new()
    void npy_xoshiro256_free(npy_xoshiro256 *p)
    void npy_xoshiro256_bitgen(npy_xoshiro256 *p, bitgen_t *bitgen)
    void npy_xoshiro256_seed(npy_xoshiro256 *p, const uint64_t *seed)
    void npy_xoshiro256_get_state(const npy_xoshiro256 *p, uint64_t *s,
                                  uint64_t *buffer, int *buffer_pos,
                                  int *has_uint32, uint32_t *uinteger)
    void npy_xoshiro256_set_state(npy_xoshiro256 *p, const uint64_t *s,
                                  const uint64_t *buffer, int buffer_pos,
                                  int has_uint32, uint32_t uinteger)


cdef class Xoshiro256(BitGenerator):
    # the first line is used to populate `__text_signature__`
    """Xoshiro256(seed=None)\n--

    BitGenerator for xoshiro256++ ([1]_) over 8 interleaved SIMD lanes.

    Parameters
    ----------
    seed : {None, int, array_like[ints], SeedSequence}, optional
        A seed to initialize the `BitGenerator`. If None, then fresh,
        unpredictable entropy will be pulled from the OS. If an ``int`` or
        ``array_like[ints]`` is passed, then it will be passed to
        `SeedSequence` to derive the initial `BitGenerator` state. One may also
        pass in a `SeedSequence` instance.

    Notes
    -----
    The generator runs 8 xoshiro256++ streams. Lane ``i`` starts at the
    seeded state advanced by ``i`` jumps of :math:`2^{128}` steps, and each
    step outputs lanes 0 to 7 in order. The lanes are generated with SIMD
    instructions (SSE2, AVX2, AVX-512 or NEON, selected at run time) into a
    buffer of 256 values; the stream does not depend on the CPU. The stream
    is not the single-lane xoshiro256++ stream of the reference code. The
    period of each lane is :math:`2^{256} - 1`.

    **State and Seeding**

    `SeedSequence` gives the 256-bit state of lane 0. Use
    `SeedSequence.spawn` for independent parallel streams.

    **Compatibility Guarantee**

    `Xoshiro256` makes a guarantee that a fixed ``seed`` will always produce
    the same random integer stream.

    References
    ----------
    .. [1] David Blackman and Sebastiano Vigna, "Scrambled linear
           pseudorandom number generators", ACM Transactions on Mathematical
           Software 47, 2021.
    """
    cdef npy_xoshiro256 *rng_state

    def __init__(self, seed=None):
        BitGenerator.__init__(self, seed)
        if self.rng_state == NULL:
            self.rng_state = npy_xoshiro256_new()
            if self.rng_state == NULL:
                raise MemoryError
        npy_xoshiro256_bitgen(self.rng_state, &self._bitgen)
        val = self._seed_seq.generate_state(4, np.uint64)
        with self.lock:
            npy_xoshiro256_seed(self.rng_state,
                                <uint64_t *> np.PyArray_DATA(val))

    def __dealloc__(self):
        npy_xoshiro256_free(self.rng_state)

    @property
    def state(self):
        """
        Get or set the PRNG state

        Returns
        -------
        state : dict
            Dictionary containing the information required to describe the
            state of the PRNG. ``state['state']['s'][reg, lane]`` is word
            ``reg`` of the lane state after the last buffer refill. The
            stream continues at ``buffer[buffer_pos]``; a ``buffer_pos`` of
            256 refills the buffer first.
        """
        cdef np.ndarray s = np.empty((4, NPY_XOSHIRO256_LANES), dtype=np.uint64)
        cdef np.ndarray buffer = np.empty(NPY_XOSHIRO256_BUFFER, dtype=np.uint64)
        cdef int buffer_pos, has_uint32
        cdef uint32_t uinteger
        with self.lock:
            npy_xoshiro256_get_state(self.rng_state, <uint64_t *> s.data,
                                     <uint64_t *> buffer.data, &buffer_pos,
                                     &has_uint32, &uinteger)
        return {'bit_generator': self.__class__.__name__,
                'state': {'s': s},
                'buffer': buffer,
                'buffer_pos': buffer_pos,
                'has_uint32': has_uint32,
                'uinteger': uinteger}

    @state.setter
    def state(self, value):
        cdef np.ndarray s = np.empty((4, NPY_XOSHIRO256_LANES), dtype=np.uint64)
        cdef np.ndarray buffer = np.empty(NPY_XOSHIRO256_BUFFER, dtype=np.uint64)
        if not isinstance(value, dict):
            raise TypeError('state must be a dict')
        bitgen = value.get('bit_generator', '')
        if bitgen != self.__class__.__name__:
            raise ValueError(f'state must be for a {self.__class__.__name__} PRNG')
        s[...] = value['state']['s']
        buffer[:] = value['buffer']
        buffer_pos = operator.index(value['buffer_pos'])
        if buffer_pos < 1 or buffer_pos > NPY_XOSHIRO256_BUFFER:
            raise ValueError(f'buffer_pos must be between 1 and {NPY_XOSHIRO256_BUFFER}')
        with self.lock:
            npy_xoshiro256_set_state(self.rng_state, <uint64_t *> s.data,
                                     <uint64_t *> buffer.data, buffer_pos,
                                     value['has_uint32'], value['uinteger'])
