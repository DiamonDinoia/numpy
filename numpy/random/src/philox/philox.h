#ifndef _RANDOMDGEN__PHILOX_H_
#define _RANDOMDGEN__PHILOX_H_

#include "numpy/npy_common.h"
#include "numpy/random/bitgen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Philox-NxW-10 (Salmon et al. 2011) on simdrng, N = number in {2, 4},
 * W = width in {32, 64}. The interface widens every word to uint64: ctr holds
 * N words, key N / 2 words, buffer N * W / 64 values. The state is numpy's
 * Philox state: the stream drains buffer[buffer_pos:], then continues with the
 * blocks at ctr + 1, ctr + 2, ... */
typedef struct npy_philox npy_philox;

/* NULL if number or width is not valid, or if there is no memory. */
npy_philox *npy_philox_new(int number, int width);
void npy_philox_free(npy_philox *p);
void npy_philox_bitgen(npy_philox *p, bitgen_t *bitgen);
void npy_philox_get_state(const npy_philox *p, uint64_t *ctr, uint64_t *key,
                          uint64_t *buffer, int *buffer_pos, int *has_uint32,
                          uint32_t *uinteger);
void npy_philox_set_state(npy_philox *p, const uint64_t *ctr,
                          const uint64_t *key, const uint64_t *buffer,
                          int buffer_pos, int has_uint32, uint32_t uinteger);

#ifdef __cplusplus
}
#endif

#endif
