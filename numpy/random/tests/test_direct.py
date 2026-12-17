import functools
import os
import pickle
import sys
from os.path import join

import pytest

import numpy as np
from numpy.random import (
    MT19937,
    PCG64,
    PCG64DXSM,
    SFC64,
    ChaCha,
    Generator,
    Philox,
    Philox2x32,
    Philox2x64,
    Philox4x32,
    RandomState,
    SeedSequence,
    Xoshiro256,
    default_rng,
)
from numpy.random._common import interface
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
)

try:
    import cffi  # noqa: F401

    MISSING_CFFI = False
except ImportError:
    MISSING_CFFI = True

try:
    import ctypes  # noqa: F401

    MISSING_CTYPES = False
except ImportError:
    MISSING_CTYPES = False

if sys.flags.optimize > 1:
    # no docstrings present to inspect when PYTHONOPTIMIZE/Py_OptimizeFlag > 1
    # cffi cannot succeed
    MISSING_CFFI = True


pwd = os.path.dirname(os.path.abspath(__file__))


def assert_state_equal(actual, target):
    for key in actual:
        if isinstance(actual[key], dict):
            assert_state_equal(actual[key], target[key])
        elif isinstance(actual[key], np.ndarray):
            assert_array_equal(actual[key], target[key])
        else:
            assert actual[key] == target[key]


def uint32_to_float32(u):
    return ((u >> np.uint32(8)) * (1.0 / 2**24)).astype(np.float32)


def uniform32_from_uint64(x):
    x = np.uint64(x)
    upper = np.array(x >> np.uint64(32), dtype=np.uint32)
    lower = np.uint64(0xffffffff)
    lower = np.array(x & lower, dtype=np.uint32)
    joined = np.column_stack([lower, upper]).ravel()
    return uint32_to_float32(joined)


def uniform32_from_uint53(x):
    x = np.uint64(x) >> np.uint64(16)
    x = np.uint32(x & np.uint64(0xffffffff))
    return uint32_to_float32(x)


def uniform32_from_uint32(x):
    return uint32_to_float32(x)


def uniform32_from_uint(x, bits):
    if bits == 64:
        return uniform32_from_uint64(x)
    elif bits == 53:
        return uniform32_from_uint53(x)
    elif bits == 32:
        return uniform32_from_uint32(x)
    else:
        raise NotImplementedError


def uniform_from_uint(x, bits):
    if bits in (64, 63, 53):
        return uniform_from_uint64(x)
    elif bits == 32:
        return uniform_from_uint32(x)


def uniform_from_uint64(x):
    return (x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


def uniform_from_uint32(x):
    out = np.empty(len(x) // 2)
    for i in range(0, len(x), 2):
        a = x[i] >> 5
        b = x[i + 1] >> 6
        out[i // 2] = (a * 67108864.0 + b) / 9007199254740992.0
    return out


def uniform_from_dsfmt(x):
    return x.view(np.double) - 1.0


def gauss_from_uint(x, n, bits):
    if bits in (64, 63):
        doubles = uniform_from_uint64(x)
    elif bits == 32:
        doubles = uniform_from_uint32(x)
    else:  # bits == 'dsfmt'
        doubles = uniform_from_dsfmt(x)
    gauss = []
    loc = 0
    x1 = x2 = 0.0
    while len(gauss) < n:
        r2 = 2
        while r2 >= 1.0 or r2 == 0.0:
            x1 = 2.0 * doubles[loc] - 1.0
            x2 = 2.0 * doubles[loc + 1] - 1.0
            r2 = x1 * x1 + x2 * x2
            loc += 2

        f = np.sqrt(-2.0 * np.log(r2) / r2)
        gauss.append(f * x2)
        gauss.append(f * x1)

    return gauss[:n]


def test_seedsequence():
    from numpy.random.bit_generator import (
        ISeedSequence,
        ISpawnableSeedSequence,
        SeedlessSeedSequence,
    )

    s1 = SeedSequence(range(10), spawn_key=(1, 2), pool_size=6)
    s1.spawn(10)
    s2 = SeedSequence(**s1.state)
    assert_equal(s1.state, s2.state)
    assert_equal(s1.n_children_spawned, s2.n_children_spawned)

    # The interfaces cannot be instantiated themselves.
    assert_raises(TypeError, ISeedSequence)
    assert_raises(TypeError, ISpawnableSeedSequence)
    dummy = SeedlessSeedSequence()
    assert_raises(NotImplementedError, dummy.generate_state, 10)
    assert len(dummy.spawn(10)) == 10


def test_generator_spawning():
    """ Test spawning new generators and bit_generators directly.
    """
    rng = np.random.default_rng()
    seq = rng.bit_generator.seed_seq
    new_ss = seq.spawn(5)
    expected_keys = [seq.spawn_key + (i,) for i in range(5)]
    assert [c.spawn_key for c in new_ss] == expected_keys

    new_bgs = rng.bit_generator.spawn(5)
    expected_keys = [seq.spawn_key + (i,) for i in range(5, 10)]
    assert [bg.seed_seq.spawn_key for bg in new_bgs] == expected_keys

    new_rngs = rng.spawn(5)
    expected_keys = [seq.spawn_key + (i,) for i in range(10, 15)]
    found_keys = [rng.bit_generator.seed_seq.spawn_key for rng in new_rngs]
    assert found_keys == expected_keys

    # Sanity check that streams are actually different:
    assert new_rngs[0].uniform() != new_rngs[1].uniform()


def test_spawn_negative_n_children():
    """Test that spawn raises ValueError for negative n_children."""
    from numpy.random.bit_generator import SeedlessSeedSequence

    rng = np.random.default_rng(42)
    seq = rng.bit_generator.seed_seq

    # Test SeedSequence.spawn
    with pytest.raises(ValueError, match="n_children must be non-negative"):
        seq.spawn(-1)

    # Test SeedlessSeedSequence.spawn
    seedless = SeedlessSeedSequence()
    with pytest.raises(ValueError, match="n_children must be non-negative"):
        seedless.spawn(-1)

    # Test BitGenerator.spawn
    with pytest.raises(ValueError, match="n_children must be non-negative"):
        rng.bit_generator.spawn(-1)

    # Test Generator.spawn
    with pytest.raises(ValueError, match="n_children must be non-negative"):
        rng.spawn(-1)


def test_non_spawnable():
    from numpy.random.bit_generator import ISeedSequence

    class FakeSeedSequence:
        def generate_state(self, n_words, dtype=np.uint32):
            return np.zeros(n_words, dtype=dtype)

    ISeedSequence.register(FakeSeedSequence)

    rng = np.random.default_rng(FakeSeedSequence())

    with pytest.raises(TypeError, match="The underlying SeedSequence"):
        rng.spawn(5)

    with pytest.raises(TypeError, match="The underlying SeedSequence"):
        rng.bit_generator.spawn(5)


# Pure-Python references for the simdrng BitGenerators. Each one is pinned to
# known answers from an independent implementation in the test_reference_* tests.
M32 = 2**32 - 1
M64 = 2**64 - 1


def _rotl(x, k, bits):
    return ((x << k) | (x >> (bits - k))) & ((1 << bits) - 1)


def _xoshiro256pp_next(s):
    # xoshiro256++, Blackman and Vigna, xoshiro256plusplus.c
    result = (_rotl((s[0] + s[3]) & M64, 23, 64) + s[0]) & M64
    t = (s[1] << 17) & M64
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45, 64)
    return result


_XOSHIRO256_JUMP = (0x180ec6d33cfd0aba, 0xd5a61266f0c9392c,
                    0xa9582618e03fc9aa, 0x39abdc4529b1661c)


def _xoshiro256pp_jump(s):
    acc = [0, 0, 0, 0]
    for word in _XOSHIRO256_JUMP:
        for b in range(64):
            if (word >> b) & 1:
                acc = [a ^ x for a, x in zip(acc, s)]
            _xoshiro256pp_next(s)
    s[:] = acc


def _xoshiro256_lanes(seed):
    lane = [int(v) for v in SeedSequence(seed).generate_state(4, np.uint64)]
    lanes = []
    for _ in range(8):
        lanes.append(list(lane))
        _xoshiro256pp_jump(lane)
    return lanes


def xoshiro256_reference(seed, count):
    """Xoshiro256: 8 lanes, lane i is the seeded state after i jumps."""
    lanes = _xoshiro256_lanes(seed)
    return np.array([_xoshiro256pp_next(lanes[i % 8]) for i in range(count)],
                    dtype=np.uint64)


def _chacha_block(key, counter, nonce, rounds):
    """One ChaCha block (Bernstein 2008) as 8 little-endian 64-bit values."""
    st = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574, *key,
          counter & M32, counter >> 32, nonce & M32, nonce >> 32]
    x = list(st)

    def quarter(a, b, c, d):
        x[a] = (x[a] + x[b]) & M32
        x[d] = _rotl(x[d] ^ x[a], 16, 32)
        x[c] = (x[c] + x[d]) & M32
        x[b] = _rotl(x[b] ^ x[c], 12, 32)
        x[a] = (x[a] + x[b]) & M32
        x[d] = _rotl(x[d] ^ x[a], 8, 32)
        x[c] = (x[c] + x[d]) & M32
        x[b] = _rotl(x[b] ^ x[c], 7, 32)

    for _ in range(rounds // 2):
        quarter(0, 4, 8, 12)
        quarter(1, 5, 9, 13)
        quarter(2, 6, 10, 14)
        quarter(3, 7, 11, 15)
        quarter(0, 5, 10, 15)
        quarter(1, 6, 11, 12)
        quarter(2, 7, 8, 13)
        quarter(3, 4, 9, 14)
    out = [(a + b) & M32 for a, b in zip(x, st)]
    return [out[2 * i] | out[2 * i + 1] << 32 for i in range(8)]


def chacha_reference(seed, rounds, count):
    """ChaCha stream: key from SeedSequence, counter and nonce 0."""
    key = [int(v) for v in SeedSequence(seed).generate_state(8, np.uint32)]
    out = []
    counter = 0
    while len(out) < count:
        out += _chacha_block(key, counter, 0, rounds)
        counter += 1
    return np.array(out[:count], dtype=np.uint64)


# (N, W): multipliers and key increments, Salmon et al. 2011 (Random123).
_PHILOX = {
    (4, 32): ((0xD2511F53, 0xCD9E8D57), (0x9E3779B9, 0xBB67AE85)),
    (2, 32): ((0xD256D193,), (0x9E3779B9,)),
    (4, 64): ((0xD2E7470EE14C6C93, 0xCA5A826395121157),
              (0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B)),
    (2, 64): ((0xD2B74407B1CE6E93,), (0x9E3779B97F4A7C15,)),
}


def _philox_block(n, w, ctr, key, rounds=10):
    mask = (1 << w) - 1
    mul, bump = _PHILOX[n, w]
    x, k = list(ctr), list(key)
    for r in range(rounds):
        if r:
            k = [(ki + bi) & mask for ki, bi in zip(k, bump)]
        p0 = mul[0] * x[0]
        if n == 2:
            x = [(p0 >> w) ^ k[0] ^ x[1], p0 & mask]
        else:
            p1 = mul[1] * x[2]
            x = [(p1 >> w) ^ x[1] ^ k[0], p1 & mask,
                 (p0 >> w) ^ x[3] ^ k[1], p0 & mask]
    return x


def _philox_values(n, w, counter, key):
    """The 64-bit values of the block at the integer counter."""
    mask = (1 << w) - 1
    blk = _philox_block(n, w, [(counter >> (w * i)) & mask for i in range(n)], key)
    if w == 64:
        return blk
    return [blk[2 * i] | blk[2 * i + 1] << 32 for i in range(n // 2)]


def philox_reference(n, w, key, count, counter=0):
    """numpy's Philox stream: the blocks at counter + 1, counter + 2, ..."""
    out = []
    while len(out) < count:
        counter = (counter + 1) % (1 << (n * w))
        out += _philox_values(n, w, counter, key)
    return np.array(out[:count], dtype=np.uint64)


def _philox_seed_key(n, w, seed):
    word = np.uint64 if w == 64 else np.uint32
    return [int(v) for v in SeedSequence(seed).generate_state(n // 2, word)]


def test_reference_xoshiro256pp():
    # Output of xoshiro256plusplus.c (prng.di.unimi.it) for s = (1, 2, 3, 4).
    s = [1, 2, 3, 4]
    assert [_xoshiro256pp_next(s) for _ in range(4)] == [
        0x0000000002800001, 0x0000000003800067,
        0x000cc00003800067, 0x000cc201994400b2]
    _xoshiro256pp_jump(s)
    assert [_xoshiro256pp_next(s) for _ in range(4)] == [
        0x966bdceb5c423710, 0x78770c15d47e19ea,
        0x84cfaae73aa9756a, 0x62408345715a13e6]


def test_reference_chacha20():
    # Monocypher crypto_chacha20_djb keystream: key bytes 0..31, nonce bytes
    # 1..8, blocks 7 and 8, read as little-endian 64-bit values.
    key = [int.from_bytes(bytes(range(4 * i, 4 * i + 4)), 'little')
           for i in range(8)]
    nonce = int.from_bytes(bytes(range(1, 9)), 'little')
    expected = [
        0x874e1bd51aba475b, 0x609d4f385259c91a, 0x6b9eaabae367ea67,
        0xc434743fb314b687, 0x6cc5243642e53d96, 0x86b35267f47e93e7,
        0x6723d93d1e9b666e, 0x9264a8fade62caf0, 0x8ae39296d9586ccb,
        0xab10840eaac5be5c, 0xedea8e7cbc38d002, 0x2d32c047ac703c0c,
        0x7f782892d27d58aa, 0x486ca78bfbac4e6f, 0xe1b6071d38505f88,
        0x336c564776f44872]
    got = _chacha_block(key, 7, nonce, 20) + _chacha_block(key, 8, nonce, 20)
    assert got == expected


def test_reference_philox():
    # Random123 known-answer vectors (kat_vectors).
    assert _philox_block(4, 32, [0] * 4, [0, 0]) == [
        0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    assert _philox_block(4, 32, [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                         [0xa4093822, 0x299f31d0]) == [
        0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    assert _philox_block(2, 32, [0, 0], [0]) == [0xff1dae59, 0x6cd10df2]
    assert _philox_block(2, 32, [0x243f6a88, 0x85a308d3], [0x13198a2e]) == [
        0xdd7ce038, 0xf62a4c12]
    assert _philox_block(4, 64, [0] * 4, [0, 0]) == [
        0x16554d9eca36314c, 0xdb20fe9d672d0fdc,
        0xd7e772cee186176b, 0x7e68b68aec7ba23b]
    assert _philox_block(4, 64, [M64] * 4, [M64, M64]) == [
        0x87b092c3013fe90b, 0x438c3c67be8d0224,
        0x9cc7d7c69cd777b6, 0xa09caebf594f0ba0]
    assert _philox_block(2, 64, [0, 0], [0]) == [
        0xca00a0459843d731, 0x66c24222c9a845b5]
    assert _philox_block(2, 64, [M64, M64], [M64]) == [
        0x65b021d60cd8310f, 0x4d02f3222f86df20]
    # The reference also gives numpy's original Philox test set.
    with open(join(pwd, './data/philox-testset-1.csv')) as csv:
        seed = int(csv.readline().split(',')[1], 0)
        data = [int(line.split(',')[1], 0) for line in csv]
    assert_equal(philox_reference(4, 64, _philox_seed_key(4, 64, seed), 1000),
                 np.array(data, dtype=np.uint64))


class Base:
    dtype = np.uint64
    data2 = data1 = {}

    @classmethod
    def setup_class(cls):
        cls.bit_generator = PCG64
        cls.bits = 64
        cls.dtype = np.uint64
        cls.seed_error_type = TypeError
        cls.invalid_init_types = []
        cls.invalid_init_values = []

    @classmethod
    def _read_csv(cls, filename):
        with open(filename) as csv:
            seed = csv.readline()
            seed = seed.split(',')
            seed = [int(s.strip(), 0) for s in seed[1:]]
            data = []
            for line in csv:
                data.append(int(line.split(',')[-1].strip(), 0))
            return {'seed': seed, 'data': np.array(data, dtype=cls.dtype)}

    def test_raw(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        uints = bit_generator.random_raw(1000)
        assert_equal(uints, self.data1['data'])

        bit_generator = self.bit_generator(*self.data1['seed'])
        uints = bit_generator.random_raw()
        assert_equal(uints, self.data1['data'][0])

        bit_generator = self.bit_generator(*self.data2['seed'])
        uints = bit_generator.random_raw(1000)
        assert_equal(uints, self.data2['data'])

    def test_random_raw(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        uints = bit_generator.random_raw(output=False)
        assert uints is None
        uints = bit_generator.random_raw(1000, output=False)
        assert uints is None

    def test_raw_tuple_size(self):
        # Fixes a bug where random_raw computed the size
        # incorrectly when a tuple was passed in. It uses sum rather than prod.
        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        bit_generator.random_raw((3, 5), output=False)
        next_uint = bit_generator.random_raw()
        bit_generator.state = state
        _ = bit_generator.random_raw((3, 5), output=True)
        assert bit_generator.random_raw() == next_uint

        with pytest.raises(ValueError, match="negative dimensions are not allowed"):
            bit_generator.random_raw((-1, 5), output=False)

    def test_gauss_inv(self):
        n = 25
        rs = RandomState(self.bit_generator(*self.data1['seed']))
        gauss = rs.standard_normal(n)
        assert_allclose(gauss,
                        gauss_from_uint(self.data1['data'], n, self.bits))

        rs = RandomState(self.bit_generator(*self.data2['seed']))
        gauss = rs.standard_normal(25)
        assert_allclose(gauss,
                        gauss_from_uint(self.data2['data'], n, self.bits))

    def test_uniform_double(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        vals = uniform_from_uint(self.data1['data'], self.bits)
        uniforms = rs.random(len(vals))
        assert_allclose(uniforms, vals)
        assert_equal(uniforms.dtype, np.float64)

        rs = Generator(self.bit_generator(*self.data2['seed']))
        vals = uniform_from_uint(self.data2['data'], self.bits)
        uniforms = rs.random(len(vals))
        assert_allclose(uniforms, vals)
        assert_equal(uniforms.dtype, np.float64)

    def test_uniform_float(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        vals = uniform32_from_uint(self.data1['data'], self.bits)
        uniforms = rs.random(len(vals), dtype=np.float32)
        assert_allclose(uniforms, vals)
        assert_equal(uniforms.dtype, np.float32)

        rs = Generator(self.bit_generator(*self.data2['seed']))
        vals = uniform32_from_uint(self.data2['data'], self.bits)
        uniforms = rs.random(len(vals), dtype=np.float32)
        assert_allclose(uniforms, vals)
        assert_equal(uniforms.dtype, np.float32)

    def test_repr(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        assert 'Generator' in repr(rs)
        assert f'{id(rs):#x}'.upper().replace('X', 'x') in repr(rs)

    def test_str(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        assert 'Generator' in str(rs)
        assert str(self.bit_generator.__name__) in str(rs)
        assert f'{id(rs):#x}'.upper().replace('X', 'x') not in str(rs)

    def test_pickle(self):
        import pickle

        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        bitgen_pkl = pickle.dumps(bit_generator)
        reloaded = pickle.loads(bitgen_pkl)
        reloaded_state = reloaded.state
        assert_array_equal(Generator(bit_generator).standard_normal(1000),
                           Generator(reloaded).standard_normal(1000))
        assert bit_generator is not reloaded
        assert_state_equal(reloaded_state, state)

        ss = SeedSequence(100)
        aa = pickle.loads(pickle.dumps(ss))
        assert_equal(ss.state, aa.state)

    def test_pickle_preserves_seed_sequence(self):
        # GH 26234
        # Add explicit test that bit generators preserve seed sequences
        import pickle

        bit_generator = self.bit_generator(*self.data1['seed'])
        ss = bit_generator.seed_seq
        bg_plk = pickle.loads(pickle.dumps(bit_generator))
        ss_plk = bg_plk.seed_seq
        assert_equal(ss.state, ss_plk.state)
        assert_equal(ss.pool, ss_plk.pool)

        bit_generator.seed_seq.spawn(10)
        bg_plk = pickle.loads(pickle.dumps(bit_generator))
        ss_plk = bg_plk.seed_seq
        assert_equal(ss.state, ss_plk.state)
        assert_equal(ss.n_children_spawned, ss_plk.n_children_spawned)

    def test_invalid_state_type(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        with pytest.raises(TypeError):
            bit_generator.state = {'1'}

    def test_invalid_state_value(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        state['bit_generator'] = 'otherBitGenerator'
        with pytest.raises(ValueError):
            bit_generator.state = state

    def test_invalid_init_type(self):
        bit_generator = self.bit_generator
        for st in self.invalid_init_types:
            with pytest.raises(TypeError):
                bit_generator(*st)

    def test_invalid_init_values(self):
        bit_generator = self.bit_generator
        for st in self.invalid_init_values:
            with pytest.raises((ValueError, OverflowError)):
                bit_generator(*st)

    def test_benchmark(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        bit_generator._benchmark(1)
        bit_generator._benchmark(1, 'double')
        with pytest.raises(ValueError):
            bit_generator._benchmark(1, 'int32')

    @pytest.mark.skipif(MISSING_CFFI, reason='cffi not available')
    def test_cffi(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        cffi_interface = bit_generator.cffi
        assert isinstance(cffi_interface, interface)
        other_cffi_interface = bit_generator.cffi
        assert other_cffi_interface is cffi_interface

    @pytest.mark.skipif(MISSING_CTYPES, reason='ctypes not available')
    def test_ctypes(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        ctypes_interface = bit_generator.ctypes
        assert isinstance(ctypes_interface, interface)
        other_ctypes_interface = bit_generator.ctypes
        assert other_ctypes_interface is ctypes_interface

    def test_getstate(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        alt_state = bit_generator.__getstate__()
        assert isinstance(alt_state, tuple)
        assert_state_equal(state, alt_state[0])
        assert isinstance(alt_state[1], SeedSequence)

class TestPhilox(Base):
    @classmethod
    def setup_class(cls):
        cls.bit_generator = Philox
        cls.bits = 64
        cls.dtype = np.uint64
        cls.data1 = cls._read_csv(
            join(pwd, './data/philox-testset-1.csv'))
        cls.data2 = cls._read_csv(
            join(pwd, './data/philox-testset-2.csv'))
        cls.seed_error_type = TypeError
        cls.invalid_init_types = []
        cls.invalid_init_values = [(1, None, 1), (-1,), (None, None, 2 ** 257 + 1)]

    def test_set_key(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        keyed = self.bit_generator(counter=state['state']['counter'],
                                   key=state['state']['key'])
        assert_state_equal(bit_generator.state, keyed.state)

    def test_valid_buffer_position(self):
        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        original_position = state["buffer_pos"]
        state["buffer_pos"] = 0
        with pytest.raises(ValueError, match="buffer_pos must be between 1 and 4"):
            bit_generator.state = state
        state["buffer_pos"] = 5
        with pytest.raises(ValueError, match="buffer_pos must be between 1 and 4"):
            bit_generator.state = state
        state["buffer_pos"] = original_position
        bit_generator.state = state  # Should not raise


class Next32:
    """next_uint32 gives the low, then the high half of one 64-bit value."""

    def test_next_uint32(self):
        seed = self.data1['seed']
        raw = self.data1['data'][:4]
        expected = np.empty(8, dtype=np.uint32)
        expected[0::2] = raw & np.uint64(M32)
        expected[1::2] = raw >> np.uint64(32)
        gen = Generator(self.bit_generator(*seed))
        first = gen.integers(0, 2**32, size=3, dtype=np.uint32)
        assert_equal(first, expected[:3])
        # The buffered high half survives a state round trip.
        state = gen.bit_generator.state
        assert state['has_uint32'] == 1
        other = self.bit_generator()
        other.state = state
        rest = Generator(other).integers(0, 2**32, size=5, dtype=np.uint32)
        assert_equal(rest, expected[3:])


class PhiloxFamily(Next32):
    number = width = None

    @classmethod
    def setup_family(cls, bit_generator, number, width):
        cls.bit_generator = bit_generator
        cls.number, cls.width = number, width
        cls.bits = 64
        cls.dtype = np.uint64
        for name, seed in (('data1', 0xdeadbeaf), ('data2', 0x0)):
            key = _philox_seed_key(number, width, seed)
            setattr(cls, name, {'seed': [seed],
                                'data': philox_reference(number, width, key, 1000)})
        cls.seed_error_type = TypeError
        cls.invalid_init_types = []
        cls.invalid_init_values = [(1, None, 1), (-1,),
                                   (None, None, 2 ** (number * width) + 1)]

    def _key(self, bit_generator):
        return [int(k) for k in bit_generator.state['state']['key']]

    test_set_key = TestPhilox.test_set_key

    def test_valid_buffer_position(self):
        values = self.number * self.width // 64
        bit_generator = self.bit_generator(*self.data1['seed'])
        state = bit_generator.state
        for bad in (0, values + 1):
            state['buffer_pos'] = bad
            with pytest.raises(ValueError,
                               match=f"buffer_pos must be between 1 and {values}"):
                bit_generator.state = state
        state['buffer_pos'] = values
        bit_generator.state = state

    def test_advance_and_jumped(self):
        n, w = self.number, self.width
        bits = n * w
        key = self._key(self.bit_generator(1234))
        # random_raw(3) leaves the counter at the block of the third value.
        used = -(-3 // (bits // 64))
        for delta in (1, 7, 2**31 + 3, 2**(bits - 1) + 5):
            bit_generator = self.bit_generator(key=key[0] if n == 2 else
                                               key[0] | key[1] << w)
            bit_generator.random_raw(3)
            bit_generator.advance(delta)
            assert_equal(bit_generator.random_raw(9),
                         philox_reference(n, w, key, 9, counter=used + delta))
        jumped = self.bit_generator(1234).jumped(3)
        assert_equal(jumped.random_raw(9),
                     philox_reference(n, w, key, 9, counter=3 << (bits // 2)))

    def test_state_machine(self):
        # numpy's original Philox: the stream drains buffer[buffer_pos:],
        # then fills the buffer with the block at counter + 1.
        n, w = self.number, self.width
        values = n * w // 64
        driver = np.random.default_rng(12345)
        bit_generator = self.bit_generator(4321)
        key = self._key(bit_generator)
        counter, buffer, pos = 0, [0] * values, values
        for step in range(300):
            k = int(driver.integers(0, 3 * values + 2))
            expected = []
            for _ in range(k):
                if pos == values:
                    counter = (counter + 1) % (1 << (n * w))
                    buffer, pos = _philox_values(n, w, counter, key), 0
                expected.append(buffer[pos])
                pos += 1
            assert_equal(bit_generator.random_raw(k),
                         np.array(expected, dtype=np.uint64))
            state = bit_generator.state
            got = sum(int(c) << (w * i)
                      for i, c in enumerate(state['state']['counter']))
            assert got == counter
            assert state['buffer_pos'] == pos
            assert_equal(state['buffer'], np.array(buffer, dtype=np.uint64))
            if step % 7 == 0:
                # A buffer that is not the block at counter is drained first.
                buffer = [int(v) for v in driver.integers(0, 2**63, size=values)]
                pos = int(driver.integers(1, values + 1))
                state['buffer'] = np.array(buffer, dtype=np.uint64)
                state['buffer_pos'] = pos
            if step % 7 == 0 or step % 3 == 0:
                bit_generator = self.bit_generator()
                bit_generator.state = state

    def test_state_at_cache_boundary(self):
        # The SIMD backend generates 256 values at a time. Read the state
        # before, at and after a refill, with and without a buffer to drain.
        n, w = self.number, self.width
        values = n * w // 64
        for pos in (1, values):
            for m in (255, 256, 257, 512):
                bit_generator = self.bit_generator(4321)
                key = self._key(bit_generator)
                state = bit_generator.state
                state['buffer_pos'] = pos
                bit_generator.state = state
                # Drain the buffer, then m values from the blocks 1, 2, ...
                bit_generator.random_raw(values - pos + m)
                state = bit_generator.state
                counter = (m - 1) // values + 1
                got = sum(int(c) << (w * i)
                          for i, c in enumerate(state['state']['counter']))
                assert got == counter
                assert state['buffer_pos'] == (m - 1) % values + 1
                assert_equal(state['buffer'],
                             np.array(_philox_values(n, w, counter, key),
                                      dtype=np.uint64))


class TestPhilox4x32(PhiloxFamily, Base):
    @classmethod
    def setup_class(cls):
        cls.setup_family(Philox4x32, 4, 32)


class TestPhilox2x32(PhiloxFamily, Base):
    @classmethod
    def setup_class(cls):
        cls.setup_family(Philox2x32, 2, 32)


class TestPhilox2x64(PhiloxFamily, Base):
    @classmethod
    def setup_class(cls):
        cls.setup_family(Philox2x64, 2, 64)


class TestPhilox4x64(PhiloxFamily, Base):
    # Philox again, against the Python reference and the state machine.
    @classmethod
    def setup_class(cls):
        cls.setup_family(Philox, 4, 64)


class TestChaCha(Next32, Base):
    rounds = 20

    @classmethod
    def setup_class(cls):
        make = functools.partial(ChaCha, rounds=cls.rounds)
        make.__name__ = 'ChaCha'
        cls.bit_generator = staticmethod(make)
        cls.bits = 64
        cls.dtype = np.uint64
        cls.data1 = {'seed': [0xdeadbeaf],
                     'data': chacha_reference(0xdeadbeaf, cls.rounds, 1000)}
        cls.data2 = {'seed': [0x0], 'data': chacha_reference(0x0, cls.rounds, 1000)}
        cls.seed_error_type = (ValueError, TypeError)
        cls.invalid_init_types = [(3.2,), ([None],), (1, None)]
        cls.invalid_init_values = [(-1,)]

    def test_rounds(self):
        bit_generator = self.bit_generator(1)
        assert bit_generator.rounds == self.rounds
        assert bit_generator.state['rounds'] == self.rounds
        with pytest.raises(ValueError, match="rounds must be 8, 12 or 20"):
            ChaCha(rounds=10)

    def test_pickle_keeps_rounds(self):
        bit_generator = self.bit_generator(5)
        bit_generator.random_raw(13)
        reloaded = pickle.loads(pickle.dumps(bit_generator))
        assert reloaded.rounds == self.rounds
        assert_equal(reloaded.random_raw(50), bit_generator.random_raw(50))

    def test_state_positions(self):
        # Small k, then k around the 256-value refills of the SIMD backend.
        for k in [*range(20), 255, 256, 257, 512, 1000]:
            bit_generator = self.bit_generator(7)
            bit_generator.random_raw(k)
            state = bit_generator.state
            assert state['state']['counter'] == k // 8
            assert state['state']['block_pos'] == k % 8
            other = ChaCha()
            other.state = state
            assert_equal(other.random_raw(20), bit_generator.random_raw(20))

    def test_spawn_keeps_rounds(self):
        parent = self.bit_generator(7)
        for child, seq in zip(parent.spawn(2), SeedSequence(7).spawn(2)):
            assert child.rounds == self.rounds
            assert_equal(child.random_raw(9),
                         ChaCha(seq, rounds=self.rounds).random_raw(9))
        child = Generator(parent).spawn(1)[0].bit_generator
        assert child.rounds == self.rounds

    def test_valid_block_position(self):
        bit_generator = self.bit_generator(7)
        state = bit_generator.state
        for bad in (-1, 8):
            state['state']['block_pos'] = bad
            with pytest.raises(ValueError, match="block_pos must be between 0 and 7"):
                bit_generator.state = state


class TestChaCha8(TestChaCha):
    rounds = 8


class TestChaCha12(TestChaCha):
    rounds = 12


class TestXoshiro256(Next32, Base):
    @classmethod
    def setup_class(cls):
        cls.bit_generator = Xoshiro256
        cls.bits = 64
        cls.dtype = np.uint64
        cls.data1 = {'seed': [0xdeadbeaf],
                     'data': xoshiro256_reference(0xdeadbeaf, 1000)}
        cls.data2 = {'seed': [0x0], 'data': xoshiro256_reference(0x0, 1000)}
        cls.seed_error_type = (ValueError, TypeError)
        cls.invalid_init_types = [(3.2,), ([None],), (1, None)]
        cls.invalid_init_values = [(-1,)]

    def test_seeded_lanes(self):
        state = Xoshiro256(0xdeadbeaf).state
        assert state['buffer_pos'] == 256
        lanes = _xoshiro256_lanes(0xdeadbeaf)
        assert_equal(state['state']['s'], np.array(lanes, dtype=np.uint64).T)

    def test_state_positions(self):
        for k in (0, 1, 255, 256, 257, 1000):
            bit_generator = Xoshiro256(9)
            bit_generator.random_raw(k)
            state = bit_generator.state
            other = Xoshiro256()
            other.state = state
            assert_equal(other.random_raw(600), bit_generator.random_raw(600))

    def test_valid_buffer_position(self):
        bit_generator = Xoshiro256(9)
        state = bit_generator.state
        for bad in (0, 257):
            state['buffer_pos'] = bad
            with pytest.raises(ValueError,
                               match="buffer_pos must be between 1 and 256"):
                bit_generator.state = state


class TestPCG64(Base):
    @classmethod
    def setup_class(cls):
        cls.bit_generator = PCG64
        cls.bits = 64
        cls.dtype = np.uint64
        cls.data1 = cls._read_csv(join(pwd, './data/pcg64-testset-1.csv'))
        cls.data2 = cls._read_csv(join(pwd, './data/pcg64-testset-2.csv'))
        cls.seed_error_type = (ValueError, TypeError)
        cls.invalid_init_types = [(3.2,), ([None],), (1, None)]
        cls.invalid_init_values = [(-1,)]

    def test_advance_symmetry(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        state = rs.bit_generator.state
        step = -0x9e3779b97f4a7c150000000000000000
        rs.bit_generator.advance(step)
        val_neg = rs.integers(10)
        rs.bit_generator.state = state
        rs.bit_generator.advance(2**128 + step)
        val_pos = rs.integers(10)
        rs.bit_generator.state = state
        rs.bit_generator.advance(10 * 2**128 + step)
        val_big = rs.integers(10)
        assert val_neg == val_pos
        assert val_big == val_pos

    def test_advance_large(self):
        rs = Generator(self.bit_generator(38219308213743))
        pcg = rs.bit_generator
        state = pcg.state["state"]
        initial_state = 287608843259529770491897792873167516365
        assert state["state"] == initial_state
        pcg.advance(sum(2**i for i in (96, 64, 32, 16, 8, 4, 2, 1)))
        state = pcg.state["state"]
        advanced_state = 135275564607035429730177404003164635391
        assert state["state"] == advanced_state


class TestPCG64DXSM(Base):
    @classmethod
    def setup_class(cls):
        cls.bit_generator = PCG64DXSM
        cls.bits = 64
        cls.dtype = np.uint64
        cls.data1 = cls._read_csv(join(pwd, './data/pcg64dxsm-testset-1.csv'))
        cls.data2 = cls._read_csv(join(pwd, './data/pcg64dxsm-testset-2.csv'))
        cls.seed_error_type = (ValueError, TypeError)
        cls.invalid_init_types = [(3.2,), ([None],), (1, None)]
        cls.invalid_init_values = [(-1,)]

    def test_advance_symmetry(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        state = rs.bit_generator.state
        step = -0x9e3779b97f4a7c150000000000000000
        rs.bit_generator.advance(step)
        val_neg = rs.integers(10)
        rs.bit_generator.state = state
        rs.bit_generator.advance(2**128 + step)
        val_pos = rs.integers(10)
        rs.bit_generator.state = state
        rs.bit_generator.advance(10 * 2**128 + step)
        val_big = rs.integers(10)
        assert val_neg == val_pos
        assert val_big == val_pos

    def test_advance_large(self):
        rs = Generator(self.bit_generator(38219308213743))
        pcg = rs.bit_generator
        state = pcg.state
        initial_state = 287608843259529770491897792873167516365
        assert state["state"]["state"] == initial_state
        pcg.advance(sum(2**i for i in (96, 64, 32, 16, 8, 4, 2, 1)))
        state = pcg.state["state"]
        advanced_state = 277778083536782149546677086420637664879
        assert state["state"] == advanced_state


class TestMT19937(Base):
    @classmethod
    def setup_class(cls):
        cls.bit_generator = MT19937
        cls.bits = 32
        cls.dtype = np.uint32
        cls.data1 = cls._read_csv(join(pwd, './data/mt19937-testset-1.csv'))
        cls.data2 = cls._read_csv(join(pwd, './data/mt19937-testset-2.csv'))
        cls.seed_error_type = ValueError
        cls.invalid_init_types = []
        cls.invalid_init_values = [(-1,)]

    def test_seed_float_array(self):
        assert_raises(TypeError, self.bit_generator, np.array([np.pi]))
        assert_raises(TypeError, self.bit_generator, np.array([-np.pi]))
        assert_raises(TypeError, self.bit_generator, np.array([np.pi, -np.pi]))
        assert_raises(TypeError, self.bit_generator, np.array([0, np.pi]))
        assert_raises(TypeError, self.bit_generator, [np.pi])
        assert_raises(TypeError, self.bit_generator, [0, np.pi])

    def test_state_tuple(self):
        rs = Generator(self.bit_generator(*self.data1['seed']))
        bit_generator = rs.bit_generator
        state = bit_generator.state
        desired = rs.integers(2 ** 16)
        tup = (state['bit_generator'], state['state']['key'],
               state['state']['pos'])
        bit_generator.state = tup
        actual = rs.integers(2 ** 16)
        assert_equal(actual, desired)
        tup = tup + (0, 0.0)
        bit_generator.state = tup
        actual = rs.integers(2 ** 16)
        assert_equal(actual, desired)

    def test_valid_state_pos(self):
        # Ensures that buffer access after setting the state is valid for
        # MT19937. The state position must be between 1 and 624 normally.
        # After jumped, however, it can be 0, so we also allow this value.
        bg = self.bit_generator(*self.data1['seed'])
        state = bg.state
        original_pos = state['state']['pos']
        state['state']['pos'] = -1
        with pytest.raises(
            ValueError,
            match='state position must be between 0 and 624'
        ):
            bg.state = state
        state['state']['pos'] = 625
        with pytest.raises(
            ValueError,
            match='state position must be between 0 and 624'
        ):
            bg.state = state
        state['state']['pos'] = original_pos
        bg.state = state  # Should not raise
        assert bg.state['state']['pos'] == original_pos

    def test_ordered_draws(self):
        # Test that draws are ordered correctly when using the state tuple
        rs = Generator(self.bit_generator(*self.data1['seed']))
        bit_generator = rs.bit_generator
        state = bit_generator.state
        a, b = bit_generator.random_raw(2)
        bit_generator.state = state
        random_float64 = rs.random()
        a = a >> 5
        b = b >> 6
        direct_float64 = (a * 67108864.0 + b) / 9007199254740992.0
        assert_allclose(random_float64, direct_float64, rtol=1e-15, atol=0.0)


class TestSFC64(Base):
    @classmethod
    def setup_class(cls):
        cls.bit_generator = SFC64
        cls.bits = 64
        cls.dtype = np.uint64
        cls.data1 = cls._read_csv(
            join(pwd, './data/sfc64-testset-1.csv'))
        cls.data2 = cls._read_csv(
            join(pwd, './data/sfc64-testset-2.csv'))
        cls.seed_error_type = (ValueError, TypeError)
        cls.invalid_init_types = [(3.2,), ([None],), (1, None)]
        cls.invalid_init_values = [(-1,)]

    def test_legacy_pickle(self):
        # Pickling format was changed in 2.0.x
        import gzip
        import pickle

        expected_state = np.array(
            [
                9957867060933711493,
                532597980065565856,
                14769588338631205282,
                13
            ],
            dtype=np.uint64
        )

        base_path = os.path.split(os.path.abspath(__file__))[0]
        pkl_file = os.path.join(base_path, "data", "sfc64_np126.pkl.gz")
        with gzip.open(pkl_file) as gz:
            sfc = pickle.load(gz)

        assert isinstance(sfc, SFC64)
        assert_equal(sfc.state["state"]["state"], expected_state)


class TestDefaultRNG:
    def test_seed(self):
        for args in [(), (None,), (1234,), ([1234, 5678],)]:
            rg = default_rng(*args)
            assert isinstance(rg.bit_generator, PCG64)

    def test_passthrough(self):
        bg = Philox()
        rg = default_rng(bg)
        assert rg.bit_generator is bg
        rg2 = default_rng(rg)
        assert rg2 is rg
        assert rg2.bit_generator is bg

    @pytest.mark.thread_unsafe(
        reason="np.random.set_bit_generator affects global state"
    )
    def test_coercion_RandomState_Generator(self):
        # use default_rng to coerce RandomState to Generator
        rs = RandomState(1234)
        rg = default_rng(rs)
        assert isinstance(rg.bit_generator, MT19937)
        assert rg.bit_generator is rs._bit_generator

        # RandomState with a non MT19937 bit generator
        _original = np.random.get_bit_generator()
        bg = PCG64(12342298)
        np.random.set_bit_generator(bg)
        rs = np.random.mtrand._rand
        rg = default_rng(rs)
        assert rg.bit_generator is bg

        # vital to get global state back to original, otherwise
        # other tests start to fail.
        np.random.set_bit_generator(_original)
