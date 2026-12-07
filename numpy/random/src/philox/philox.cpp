#include "philox.h"

#include <array>
#include <new>

#include "../simdrng/bitgen.hpp"
#if SIMDRNG_DISPATCH
#include <simdrng/philox_simd.hpp>
#else
#include <simdrng/philox.hpp>
#endif

struct npy_philox {
  virtual ~npy_philox() = default;
  virtual void bitgen(bitgen_t *bg) noexcept = 0;
  virtual void get_state(uint64_t *ctr, uint64_t *key, uint64_t *buffer, int *buffer_pos, int *has_uint32,
                         uint32_t *uinteger) const noexcept = 0;
  virtual void set_state(const uint64_t *ctr, const uint64_t *key, const uint64_t *buffer, int buffer_pos,
                         int has_uint32, uint32_t uinteger) noexcept = 0;
};

namespace {

#if !SIMDRNG_DISPATCH
// The part of the PhiloxSIMD interface that philox_stream uses, on the scalar Philox.
template <std::uint8_t N, std::uint8_t W> class philox_cached {
  using scalar = simdrng::Philox<N, W, 10>;

public:
  static constexpr std::uint16_t CACHE_SIZE = 256;

  philox_cached(const typename scalar::key_type &key, const typename scalar::counter_type &counter) noexcept
      : m_gen(key, counter) {}

  std::uint64_t operator()() noexcept {
    if (m_index == 0) SIMDRNG_UNLIKELY
      for (auto &v : m_cache)
        v = m_gen();
    return m_cache[m_index++];
  }

  // The counter of the next block to generate.
  typename scalar::counter_type getCounterForSerde() const noexcept { return m_gen.getCounterForSerde(); }
  std::uint8_t cache_index() const noexcept { return m_index; }
  void set_cache_index(std::uint8_t idx) noexcept { m_index = idx; }
  std::array<std::uint64_t, CACHE_SIZE> &cache() noexcept { return m_cache; }

private:
  scalar m_gen;
  std::array<std::uint64_t, CACHE_SIZE> m_cache{};
  std::uint8_t m_index = 0;
};
#endif

template <std::uint8_t N, std::uint8_t W> struct philox_stream {
  using scalar = simdrng::Philox<N, W, 10>;
#if SIMDRNG_DISPATCH
  using rng_type = simdrng::PhiloxSIMD<N, W, 10>;
#else
  using rng_type = philox_cached<N, W>;
#endif
  using counter_type = typename scalar::counter_type;
  using key_type = typename scalar::key_type;
  static constexpr int RPB = scalar::RESULTS_PER_BLOCK;

  rng_type rng{key_type{}, counter_type{}};
  key_type key{};
  counter_type start{};         // counter of the first block rng generates
  std::uint64_t buffer[RPB]{};  // numpy's Philox buffer, as set_state got it

  // le_words for the packed 32-bit words; it is its own inverse.
  static std::uint64_t order(std::uint64_t v) noexcept {
    if constexpr (W == 32)
      return npy_simdrng::le_words(v);
    else
      return v;
  }
  template <class G> static std::uint64_t draw(G &g) noexcept { return order(g()); }

  std::uint64_t operator()() noexcept { return draw(rng); }

  // (a - b) mod 2^64: the blocks rng generated since start.
  static std::uint64_t diff(const counter_type &a, const counter_type &b) noexcept {
    if constexpr (W == 64)
      return a[0] - b[0];
    else
      return ((std::uint64_t{a[1]} << 32) | a[0]) - ((std::uint64_t{b[1]} << 32) | b[0]);
  }

  // c + k (k < 2^64), modulo 2^(N*W).
  static counter_type add(counter_type c, std::uint64_t k) noexcept {
    for (auto &w : c) {
      if constexpr (W == 64) {
        w += k;
        k = w < k ? 1 : 0;
      } else {
        const std::uint64_t s = std::uint64_t{w} + (k & 0xffffffffu);
        w = static_cast<std::uint32_t>(s);
        k = (k >> 32) + (s >> 32);
      }
    }
    return c;
  }

  // c - 1, modulo 2^(N*W).
  static counter_type dec(counter_type c) noexcept {
    for (auto &w : c)
      if (w-- != 0)
        break;
    return c;
  }
};

template <std::uint8_t N, std::uint8_t W> struct philox_impl final : npy_philox {
  using stream = philox_stream<N, W>;
  npy_simdrng::generator<stream> g;

  void bitgen(bitgen_t *bg) noexcept override { g.bitgen(bg); }

  void get_state(uint64_t *ctr, uint64_t *key, uint64_t *buffer, int *buffer_pos, int *has_uint32,
                 uint32_t *uinteger) const noexcept override {
    const stream &s = g.rng;
    constexpr unsigned CACHE = stream::rng_type::CACHE_SIZE;
    const std::uint64_t blocks = stream::diff(s.rng.getCounterForSerde(), s.start);
    const unsigned idx = s.rng.cache_index();
    typename stream::counter_type c;
    if (blocks == 0) {
      // rng still drains the tail of numpy's buffer from the cache end.
      c = stream::dec(s.start);
      for (int i = 0; i < stream::RPB; ++i)
        buffer[i] = s.buffer[i];
      *buffer_pos = idx == 0 ? stream::RPB : static_cast<int>(idx + stream::RPB - CACHE);
    } else {
      // numpy's buffer holds the block of the last value drawn.
      const std::uint64_t consumed = blocks * stream::RPB - (idx == 0 ? 0 : CACHE - idx);
      c = stream::add(s.start, (consumed - 1) / stream::RPB);
      typename stream::scalar block(s.key, c);
      for (int i = 0; i < stream::RPB; ++i)
        buffer[i] = stream::draw(block);
      *buffer_pos = static_cast<int>((consumed - 1) % stream::RPB) + 1;
    }
    for (int i = 0; i < N; ++i)
      ctr[i] = c[i];
    for (int i = 0; i < N / 2; ++i)
      key[i] = s.key[i];
    *has_uint32 = g.has_uint32;
    *uinteger = g.uinteger;
  }

  void set_state(const uint64_t *ctr, const uint64_t *key, const uint64_t *buffer, int buffer_pos, int has_uint32,
                 uint32_t uinteger) noexcept override {
    stream &s = g.rng;
    typename stream::counter_type c;
    for (int i = 0; i < N; ++i)
      c[i] = static_cast<typename stream::scalar::word_type>(ctr[i]);
    for (int i = 0; i < N / 2; ++i)
      s.key[i] = static_cast<typename stream::scalar::word_type>(key[i]);
    s.start = stream::add(c, 1);
    s.rng = typename stream::rng_type(s.key, s.start);
    for (int i = 0; i < stream::RPB; ++i)
      s.buffer[i] = buffer[i];
    // Park the unread buffer tail at the cache end: rng returns it before its
    // first block. The caller checks 1 <= buffer_pos <= RPB.
    constexpr unsigned CACHE = stream::rng_type::CACHE_SIZE;
    const unsigned rem = static_cast<unsigned>(stream::RPB - buffer_pos);
    for (unsigned i = 0; i < rem; ++i)
      s.rng.cache()[CACHE - rem + i] = stream::order(buffer[buffer_pos + i]);
    s.rng.set_cache_index(static_cast<std::uint8_t>(CACHE - rem));  // rem == 0: refill on the next draw
    g.has_uint32 = has_uint32;
    g.uinteger = uinteger;
  }
};

}  // namespace

extern "C" {

npy_philox *npy_philox_new(int number, int width) {
  if (number == 4 && width == 64)
    return new (std::nothrow) philox_impl<4, 64>;
  if (number == 4 && width == 32)
    return new (std::nothrow) philox_impl<4, 32>;
  if (number == 2 && width == 64)
    return new (std::nothrow) philox_impl<2, 64>;
  if (number == 2 && width == 32)
    return new (std::nothrow) philox_impl<2, 32>;
  return nullptr;
}

void npy_philox_free(npy_philox *p) { delete p; }

void npy_philox_bitgen(npy_philox *p, bitgen_t *bitgen) { p->bitgen(bitgen); }

void npy_philox_get_state(const npy_philox *p, uint64_t *ctr, uint64_t *key, uint64_t *buffer, int *buffer_pos,
                          int *has_uint32, uint32_t *uinteger) {
  p->get_state(ctr, key, buffer, buffer_pos, has_uint32, uinteger);
}

void npy_philox_set_state(npy_philox *p, const uint64_t *ctr, const uint64_t *key, const uint64_t *buffer,
                          int buffer_pos, int has_uint32, uint32_t uinteger) {
  p->set_state(ctr, key, buffer, buffer_pos, has_uint32, uinteger);
}

}  // extern "C"
