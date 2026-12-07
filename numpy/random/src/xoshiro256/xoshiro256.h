#ifndef _RANDOMDGEN__XOSHIRO256_H_
#define _RANDOMDGEN__XOSHIRO256_H_

#include "numpy/npy_common.h"
#include "numpy/random/bitgen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* xoshiro256++ (Blackman and Vigna 2019) on simdrng, 8 interleaved lanes:
 * lane i starts at the seed state advanced by i * 2^128 steps, and each step
 * gives lanes 0..7 in order. s[reg * 8 + lane] holds the lane states after the
 * last refill of the 256-value buffer. The stream continues at
 * buffer[buffer_pos]; buffer_pos 256 refills first. */
#define NPY_XOSHIRO256_LANES 8
#define NPY_XOSHIRO256_BUFFER 256

typedef struct npy_xoshiro256 npy_xoshiro256;

/* NULL if there is no memory. */
npy_xoshiro256 *npy_xoshiro256_new(void);
void npy_xoshiro256_free(npy_xoshiro256 *p);
void npy_xoshiro256_bitgen(npy_xoshiro256 *p, bitgen_t *bitgen);
/* seed: the 4-word lane 0 state; it must not be all zero. */
void npy_xoshiro256_seed(npy_xoshiro256 *p, const uint64_t *seed);
void npy_xoshiro256_get_state(const npy_xoshiro256 *p, uint64_t *s,
                              uint64_t *buffer, int *buffer_pos,
                              int *has_uint32, uint32_t *uinteger);
void npy_xoshiro256_set_state(npy_xoshiro256 *p, const uint64_t *s,
                              const uint64_t *buffer, int buffer_pos,
                              int has_uint32, uint32_t uinteger);

#ifdef __cplusplus
}
#endif

#endif
