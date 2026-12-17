#cython: binding=True

import operator

import numpy as np
cimport numpy as np

from libc.stdint cimport uint32_t, uint64_t
from numpy.random cimport BitGenerator, bitgen_t

__all__ = ['ChaCha']

np.import_array()

cdef extern from 'src/chacha/chacha.h':
    ctypedef struct npy_chacha:
        pass

    npy_chacha *npy_chacha_new(int rounds)
    void npy_chacha_free(npy_chacha *p)
    void npy_chacha_bitgen(npy_chacha *p, bitgen_t *bitgen)
    void npy_chacha_get_state(const npy_chacha *p, uint32_t *key,
                              uint64_t *counter, uint64_t *nonce,
                              int *block_pos, int *has_uint32,
                              uint32_t *uinteger)
    void npy_chacha_set_state(npy_chacha *p, const uint32_t *key,
                              uint64_t counter, uint64_t nonce, int block_pos,
                              int has_uint32, uint32_t uinteger)


cdef class ChaCha(BitGenerator):
    # the first line is used to populate `__text_signature__`
    """ChaCha(seed=None, *, rounds=20)\n--

    BitGenerator for the ChaCha stream cipher core (Bernstein, [1]_).

    Parameters
    ----------
    seed : {None, int, array_like[ints], SeedSequence}, optional
        A seed to initialize the `BitGenerator`. If None, then fresh,
        unpredictable entropy will be pulled from the OS. If an ``int`` or
        ``array_like[ints]`` is passed, then it will be passed to
        `SeedSequence` to derive the initial `BitGenerator` state. One may also
        pass in a `SeedSequence` instance.
    rounds : {8, 12, 20}, optional
        Number of ChaCha rounds. ChaCha20 is the stream cipher of RFC 8439.
        Fewer rounds are faster.

    Notes
    -----
    Each 64-byte ChaCha block is a function of a 256-bit key, a 64-bit
    block counter and a 64-bit nonce, and gives eight 64-bit values. The
    blocks are generated with SIMD instructions (SSE2, AVX2, AVX-512 or
    NEON, selected at run time); the stream does not depend on the CPU.

    **State and Seeding**

    `SeedSequence` gives the 256-bit key. The counter and the nonce start
    at 0. Use `SeedSequence.spawn` for independent parallel streams.

    **Compatibility Guarantee**

    `ChaCha` makes a guarantee that a fixed ``seed`` and ``rounds`` will
    always produce the same random integer stream.

    References
    ----------
    .. [1] Daniel J. Bernstein, "ChaCha, a variant of Salsa20", 2008.
    """
    cdef npy_chacha *rng_state
    cdef readonly int rounds

    def __init__(self, seed=None, *, rounds=20):
        BitGenerator.__init__(self, seed)
        self._set_rounds(rounds)
        key = self._seed_seq.generate_state(8, np.uint32)
        self._set_state(key, 0, 0, 0, 0, 0)

    def __dealloc__(self):
        npy_chacha_free(self.rng_state)

    def spawn(self, int n_children):
        """
        spawn(n_children)

        Create new independent child bit generators with the rounds of this
        one. See `BitGenerator.spawn`.
        """
        # BitGenerator.spawn makes type(self)(seed=s), which has rounds=20.
        return [type(self)(child.seed_seq, rounds=self.rounds)
                for child in BitGenerator.spawn(self, n_children)]

    cdef _set_rounds(self, rounds):
        if rounds not in (8, 12, 20):
            raise ValueError('rounds must be 8, 12 or 20')
        if self.rng_state != NULL and rounds == self.rounds:
            return
        npy_chacha_free(self.rng_state)
        self.rng_state = npy_chacha_new(rounds)
        if self.rng_state == NULL:
            raise MemoryError
        self.rounds = rounds
        npy_chacha_bitgen(self.rng_state, &self._bitgen)

    cdef _set_state(self, key, uint64_t counter, uint64_t nonce, int block_pos,
                    int has_uint32, uint32_t uinteger):
        cdef np.ndarray key_a = np.empty(8, dtype=np.uint32)
        key_a[:] = key
        with self.lock:
            npy_chacha_set_state(self.rng_state, <uint32_t *> key_a.data,
                                 counter, nonce, block_pos, has_uint32,
                                 uinteger)

    @property
    def state(self):
        """
        Get or set the PRNG state

        Returns
        -------
        state : dict
            Dictionary containing the information required to describe the
            state of the PRNG. The returned dictionary is a new object, not a
            view of the generator's internal state.
        """
        cdef np.ndarray key = np.empty(8, dtype=np.uint32)
        cdef uint64_t counter, nonce
        cdef int block_pos, has_uint32
        cdef uint32_t uinteger
        with self.lock:
            npy_chacha_get_state(self.rng_state, <uint32_t *> key.data,
                                 &counter, &nonce, &block_pos, &has_uint32,
                                 &uinteger)
        return {'bit_generator': self.__class__.__name__,
                'state': {'key': key, 'counter': counter, 'nonce': nonce,
                          'block_pos': block_pos},
                'rounds': self.rounds,
                'has_uint32': has_uint32,
                'uinteger': uinteger}

    @state.setter
    def state(self, value):
        if not isinstance(value, dict):
            raise TypeError('state must be a dict')
        bitgen = value.get('bit_generator', '')
        if bitgen != self.__class__.__name__:
            raise ValueError(f'state must be for a {self.__class__.__name__} PRNG')
        st = value['state']
        block_pos = operator.index(st['block_pos'])
        if block_pos < 0 or block_pos > 7:
            raise ValueError('block_pos must be between 0 and 7')
        with self.lock:
            self._set_rounds(value['rounds'])
            self._set_state(st['key'], st['counter'], st['nonce'],
                            block_pos, value['has_uint32'],
                            value['uinteger'])
