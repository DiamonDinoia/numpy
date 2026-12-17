#include "xoshiro256.h"

#include <array>
#include <new>
#include <utility>

#include "../simdrng/bitgen.hpp"
#include <simdrng/xoshiro_scalar.hpp>
#if SIMDRNG_DISPATCH
#include <simdrng/xoshiro_simd.hpp>
#endif

namespace {

constexpr int LANES = NPY_XOSHIRO256_LANES;
constexpr int BUFFER = NPY_XOSHIRO256_BUFFER;

#if SIMDRNG_DISPATCH
using stream = simdrng::XoshiroSIMD;
static_assert(stream::LANES == LANES);
#else
// The XoshiroSIMD stream in scalar code, for CPU families without a SIMD tier.
struct stream {
  std::array<simdrng::XoshiroScalar, LANES> lanes{
      simdrng::XoshiroScalar{0}, simdrng::XoshiroScalar{0}, simdrng::XoshiroScalar{0}, simdrng::XoshiroScalar{0},
      simdrng::XoshiroScalar{0}, simdrng::XoshiroScalar{0}, simdrng::XoshiroScalar{0}, simdrng::XoshiroScalar{0}};
  std::array<std::uint64_t, BUFFER> buf{};
  std::uint8_t index = 0;

  explicit stream(std::uint64_t) noexcept {}

  std::uint64_t operator()() noexcept {
    if (index == 0)
      for (int i = 0; i < BUFFER; ++i)
        buf[i] = lanes[i % LANES]();
    return buf[index++];
  }
  void get_flat_state(std::uint64_t *out) const noexcept {
    for (int lane = 0; lane < LANES; ++lane)
      for (int reg = 0; reg < 4; ++reg)
        out[reg * LANES + lane] = lanes[lane].getState()[reg];
  }
  void set_flat_state(const std::uint64_t *in) noexcept {
    for (int lane = 0; lane < LANES; ++lane)
      lanes[lane].setState({in[lane], in[LANES + lane], in[2 * LANES + lane], in[3 * LANES + lane]});
  }
  const std::array<std::uint64_t, BUFFER> &cache() const noexcept { return buf; }
  std::array<std::uint64_t, BUFFER> &cache() noexcept { return buf; }
  std::uint8_t cache_index() const noexcept { return index; }
  void set_cache_index(std::uint8_t i) noexcept { index = i; }
};
#endif

// cache_index() is a uint8_t: it wraps to 0, a refill, at the cache end.
static_assert(BUFFER == 256 && sizeof(std::declval<stream &>().cache()) == BUFFER * sizeof(std::uint64_t));

struct seeded_stream {
  stream rng{0};
  std::uint64_t operator()() noexcept { return rng(); }
};

}  // namespace

struct npy_xoshiro256 {
  npy_simdrng::generator<seeded_stream> g;
};

extern "C" {

npy_xoshiro256 *npy_xoshiro256_new(void) { return new (std::nothrow) npy_xoshiro256; }

void npy_xoshiro256_free(npy_xoshiro256 *p) { delete p; }

void npy_xoshiro256_bitgen(npy_xoshiro256 *p, bitgen_t *bitgen) { p->g.bitgen(bitgen); }

void npy_xoshiro256_seed(npy_xoshiro256 *p, const uint64_t *seed) {
  simdrng::XoshiroScalar lane{0};
  lane.setState({seed[0], seed[1], seed[2], seed[3]});
  std::uint64_t s[4 * LANES];
  for (int i = 0; i < LANES; ++i) {
    for (int reg = 0; reg < 4; ++reg)
      s[reg * LANES + i] = lane.getState()[reg];
    lane.jump();
  }
  const std::uint64_t buffer[BUFFER] = {};
  npy_xoshiro256_set_state(p, s, buffer, BUFFER, 0, 0);
}

void npy_xoshiro256_get_state(const npy_xoshiro256 *p, uint64_t *s, uint64_t *buffer, int *buffer_pos,
                              int *has_uint32, uint32_t *uinteger) {
  const stream &rng = p->g.rng.rng;
  rng.get_flat_state(s);
  for (int i = 0; i < BUFFER; ++i)
    buffer[i] = rng.cache()[i];
  // Index 0 means the next draw refills the buffer.
  *buffer_pos = rng.cache_index() == 0 ? BUFFER : rng.cache_index();
  *has_uint32 = p->g.has_uint32;
  *uinteger = p->g.uinteger;
}

void npy_xoshiro256_set_state(npy_xoshiro256 *p, const uint64_t *s, const uint64_t *buffer, int buffer_pos,
                              int has_uint32, uint32_t uinteger) {
  stream &rng = p->g.rng.rng;
  rng.set_flat_state(s);
  for (int i = 0; i < BUFFER; ++i)
    rng.cache()[i] = buffer[i];
  // The caller checks 1 <= buffer_pos <= BUFFER; BUFFER wraps to index 0, a refill.
  rng.set_cache_index(static_cast<std::uint8_t>(buffer_pos));
  p->g.has_uint32 = has_uint32;
  p->g.uinteger = uinteger;
}

}  // extern "C"
