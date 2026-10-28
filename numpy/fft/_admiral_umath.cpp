/*
 * FFT gufunc loops for numpy, running on the Admiral FFT engine
 * (float, double and long double; the engine's long double backend is the
 * scalar path in admiral/detail/scalar_fft.hpp, included by
 * subprojects/admiral.wrap).
 *
 * Full-length lines at any stride run one admiral::strides_plan per call: unit
 * batch strides take the batched SIMD column pass straight out of the source
 * (no gather), unit line strides are contiguous rows, and anything else moves
 * cache-resident groups of columns through scratch (float/double only). Only
 * pad/truncate (nin != nout), non-positive strides and long double still stage
 * lines by hand below.
 */
#define NPY_NO_DEPRECATED_API NPY_API_VERSION

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <assert.h>

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "numpy/arrayobject.h"
#include "numpy/ufuncobject.h"

#include "npy_config.h"

#include <admiral/admiral.hpp>

/*
 * Admiral plans pay their route planner (float/double) and twiddle tables up
 * front, so repeat transforms of one size reuse plans from these caches.
 * They are thread_local: Admiral plans are const but not reentrant, and
 * ufuncs can run on several threads at once. Bounded by a simple
 * clear-on-full rule. nthreads=1: ufunc inner loops must stay serial.
 */
constexpr size_t plan_cache_cap = 64;

template <typename Cache, typename... Args>
static const typename Cache::mapped_type &
cached_plan(Cache &cache, const typename Cache::key_type &key, Args&&... args)
{
    auto it = cache.find(key);
    if (it == cache.end()) {
        if (cache.size() >= plan_cache_cap) {
            cache.clear();
        }
        it = cache.try_emplace(key, std::forward<Args>(args)...).first;
    }
    return it->second;
}

template <typename T>
static const admiral::plan<T> &
cached_c2c_plan(size_t n)
{
    static thread_local std::unordered_map<size_t, admiral::plan<T>> cache;
    return cached_plan(cache, n, n, admiral::options{.nthreads = 1});
}

template <typename T>
static const admiral::plan_r2c<T> &
cached_r2c_plan(size_t n)
{
    static thread_local std::unordered_map<size_t, admiral::plan_r2c<T>> cache;
    return cached_plan(cache, n, n, admiral::options{.nthreads = 1});
}

/* Key for the strides_plan cache: the line length and all six geometry numbers. */
struct strides_key {
    size_t len, nbatch, in_stride, in_dist, out_stride, out_dist;
    bool operator==(const strides_key &o) const {
        return len == o.len && nbatch == o.nbatch && in_stride == o.in_stride &&
               in_dist == o.in_dist && out_stride == o.out_stride &&
               out_dist == o.out_dist;
    }
};

struct strides_key_hash {
    size_t operator()(const strides_key &k) const {
        /* Six size_ts, mixed down; collisions only cost a plan rebuild. */
        std::uint64_t h = k.len;
        h = h * UINT64_C(0x9E3779B97F4A7C15) ^ k.nbatch;
        h = h * UINT64_C(0x9E3779B97F4A7C15) ^ k.in_stride;
        h = h * UINT64_C(0x9E3779B97F4A7C15) ^ k.in_dist;
        h = h * UINT64_C(0x9E3779B97F4A7C15) ^ k.out_stride;
        h = h * UINT64_C(0x9E3779B97F4A7C15) ^ k.out_dist;
        return (size_t)(h ^ (h >> 32));
    }
};

template <typename T>
static const admiral::strides_plan<T> &
cached_strides_plan(const strides_key &key)
{
    static thread_local std::unordered_map<strides_key, admiral::strides_plan<T>,
                                           strides_key_hash> cache;
    return cached_plan(cache, key, key.len, key.nbatch, key.in_stride, key.in_dist,
                       key.out_stride, key.out_dist, admiral::options{.nthreads = 1});
}

/*
 * In order to ensure that C++ exceptions are converted to Python
 * ones before crossing over to the C machinery, we must catch them.
 * This template can be used to wrap a C++ written ufunc to do this via:
 *      wrap_legacy_cpp_ufunc<cpp_ufunc>
 */
template<PyUFuncGenericFunction cpp_ufunc>
static void
wrap_legacy_cpp_ufunc(char **args, npy_intp const *dimensions,
                      npy_intp const *steps, void *func)
{
    NPY_ALLOW_C_API_DEF
    try {
        cpp_ufunc(args, dimensions, steps, func);
    }
    catch (std::bad_alloc& e) {
        NPY_ALLOW_C_API;
        PyErr_NoMemory();
        NPY_DISABLE_C_API;
    }
    catch (const std::exception& e) {
        NPY_ALLOW_C_API;
        PyErr_SetString(PyExc_RuntimeError, e.what());
        NPY_DISABLE_C_API;
    }
}

/*
 * Transfer to and from a contiguous buffer.
 * copy_input: copy min(nin, n) elements from input to buffer and zero rest.
 * copy_output: copy n elements from buffer to output.
 */
template <typename T>
static inline void
copy_input(char *in, npy_intp step_in, size_t nin,
           T buff[], size_t n)
{
    size_t ncopy = nin <= n ? nin : n;
    if (step_in == (npy_intp)sizeof(T)) {
        std::memcpy(buff, in, ncopy * sizeof(T));
    }
    else {
        char *ip = in;
        for (size_t i = 0; i < ncopy; i++, ip += step_in) {
            buff[i] = *(T *)ip;
        }
    }
    for (size_t i = ncopy; i < n; i++) {
        buff[i] = 0;
    }
}

template <typename T>
static inline void
copy_output(T buff[], char *out, npy_intp step_out, size_t n)
{
    if (step_out == (npy_intp)sizeof(T)) {
        std::memcpy(out, buff, n * sizeof(T));
        return;
    }
    char *op = out;
    for (size_t i = 0; i < n; i++, op += step_out) {
        *(T *)op = buff[i];
    }
}

/*
 * Gufunc loops calling the Admiral engine.
 */
template <typename T>
static void
fft_loop(char **args, npy_intp const *dimensions, npy_intp const *steps,
         void *func)
{
    char *ip = args[0], *fp = args[1], *op = args[2];
    size_t n_outer = (size_t)dimensions[0];
    npy_intp si = steps[0], sf = steps[1], so = steps[2];
    size_t nin = (size_t)dimensions[1], nout = (size_t)dimensions[2];
    npy_intp step_in = steps[3], step_out = steps[4];
    bool direction = *((bool *)func); /* FORWARD or BACKWARD */

    assert (nout > 0);

    /*
     * Fast path: full-length lines at any positive stride, one engine call for
     * the whole chunk. sf == 0 means the scale factor is a broadcast scalar
     * (numpy always passes one), so a single plan call carries it. strides_plan
     * is float/double only; long double falls through to the staging loops.
     */
    if constexpr (admiral::detail::is_simd_precision_v<T>) {
        const npy_intp cs = (npy_intp)sizeof(std::complex<T>);
        if (nin == nout && n_outer > 0 && sf == 0 &&
                si > 0 && so > 0 && step_in > 0 && step_out > 0) {
            const strides_key key{nout, (size_t)n_outer,
                                (size_t)(step_in / cs), (size_t)(si / cs),
                                (size_t)(step_out / cs), (size_t)(so / cs)};
            if (getenv("ADM_VERBOSE"))
                fprintf(stderr,
                        "fft_loop lines: nout=%zu n_outer=%zu si=%ld so=%ld pin=%ld pout=%ld sf=%ld ip=%p op=%p dir=%d fct=%g\n",
                        nout, n_outer, (long)si, (long)so, (long)step_in,
                        (long)step_out, (long)sf, (void*)ip, (void*)op,
                        (int)direction, (double)*(T *)fp);
            const auto &lp = cached_strides_plan<T>(key);
            if (direction) {
                lp.forward((const std::complex<T> *)ip, (std::complex<T> *)op,
                           *(T *)fp);
            }
            else {
                lp.inverse((const std::complex<T> *)ip, (std::complex<T> *)op,
                           *(T *)fp);
            }
            return;
        }
    }

    const auto &plan = cached_c2c_plan<T>(nout);
    auto buffered = (step_out != (npy_intp)sizeof(std::complex<T>));
    std::vector<std::complex<T>> buff(buffered ? nout : 0);
    for (size_t i = 0; i < n_outer; i++, ip += si, fp += sf, op += so) {
        std::complex<T> *dst = buffered ? buff.data()
                                        : (std::complex<T> *)op;
        if (ip != (char*)dst) {
            copy_input(ip, step_in, nin, dst, nout);
        }
        if (direction) {
            plan.forward(dst, *(T *)fp);
        }
        else {
            plan.inverse(dst, *(T *)fp);
        }
        if (buffered) {
            copy_output(dst, op, step_out, nout);
        }
    }
    return;
}

template <typename T>
static void
rfft_impl(char **args, npy_intp const *dimensions, npy_intp const *steps,
          void *func, size_t npts)
{
    char *ip = args[0], *fp = args[1], *op = args[2];
    size_t n_outer = (size_t)dimensions[0];
    npy_intp si = steps[0], sf = steps[1], so = steps[2];
    size_t nin = (size_t)dimensions[1], nout = (size_t)dimensions[2];
    npy_intp step_in = steps[3], step_out = steps[4];

    assert (nout > 0 && nout == npts / 2 + 1);

    /*
     * Out-of-place r2c: a contiguous full-length (or truncated) input line
     * feeds the engine directly; anything else is staged contiguous (and
     * zero-padded to npts). The spectrum lands in the output or a buffer.
     */
    const auto &plan = cached_r2c_plan<T>(npts);
    auto buffered = (step_out != (npy_intp)sizeof(std::complex<T>));
    std::vector<std::complex<T>> obuff(buffered ? nout : 0);
    std::vector<T> ibuff(step_in == (npy_intp)sizeof(T) && nin >= npts ? 0 : npts);
    size_t nin_used = nin <= npts ? nin : npts;
    for (size_t i = 0; i < n_outer; i++, ip += si, fp += sf, op += so) {
        const T *src = (T *)ip;
        if (!ibuff.empty()) {
            copy_input(ip, step_in, nin_used, ibuff.data(), npts);
            src = ibuff.data();
        }
        std::complex<T> *dst = buffered ? obuff.data()
                                        : (std::complex<T> *)op;
        plan.forward(src, dst, *(T *)fp);
        if (buffered) {
            copy_output(dst, op, step_out, nout);
        }
    }
    return;
}

/*
 * For the forward real, we cannot know what the requested number of points is
 * just based on the number of points in the complex output array (e.g., 10
 * and 11 real input points both lead to 6 complex output points), so we
 * define versions for both even and odd number of points.
 */
template <typename T>
static void
rfft_n_even_loop(char **args, npy_intp const *dimensions, npy_intp const *steps, void *func)
{
    size_t nout = (size_t)dimensions[2];
    assert (nout > 0);
    size_t npts = 2 * nout - 2;
    rfft_impl<T>(args, dimensions, steps, func, npts);
}

template <typename T>
static void
rfft_n_odd_loop(char **args, npy_intp const *dimensions, npy_intp const *steps, void *func)
{
    size_t nout = (size_t)dimensions[2];
    assert (nout > 0);
    size_t npts = 2 * nout - 1;
    rfft_impl<T>(args, dimensions, steps, func, npts);
}

template <typename T>
static void
irfft_loop(char **args, npy_intp const *dimensions, npy_intp const *steps, void *func)
{
    char *ip = args[0], *fp = args[1], *op = args[2];
    size_t n_outer = (size_t)dimensions[0];
    ptrdiff_t si = steps[0], sf = steps[1], so = steps[2];
    size_t nin = (size_t)dimensions[1], nout = (size_t)dimensions[2];
    ptrdiff_t step_in = steps[3], step_out = steps[4];

    assert(nout > 0);

    /*
     * Out-of-place c2r: the spectrum is staged contiguous (and zero-padded
     * to nout/2+1); Admiral overwrites its spectrum input, so the staging
     * buffer owns it. The imaginary parts of DC (always) and Nyquist (even
     * nout) are dropped, matching the historical packing semantics.
     */
    const size_t nspec = nout / 2 + 1;
    const auto &plan = cached_r2c_plan<T>(nout);
    auto buffered = (step_out != (ptrdiff_t)sizeof(T));
    std::vector<T> obuff(buffered ? nout : 0);
    std::vector<std::complex<T>> spec(nspec);
    size_t nin_used = nin <= nspec ? nin : nspec;
    for (size_t i = 0; i < n_outer; i++, ip += si, fp += sf, op += so) {
        copy_input(ip, step_in, nin_used, spec.data(), nspec);
        spec[0].imag((T)0);
        if (nout % 2 == 0) {
            spec[nspec - 1].imag((T)0);
        }
        T *dst = buffered ? obuff.data() : (T *)op;
        plan.inverse(spec.data(), dst, *(T *)fp);
        if (buffered) {
            copy_output(dst, op, step_out, nout);
        }
    }
    return;
}

static bool fft_forward_data = true;
static bool fft_backward_data = false;

static PyUFuncGenericFunction fft_functions[] = {
    wrap_legacy_cpp_ufunc<fft_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<fft_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<fft_loop<npy_longdouble>>
};
static const char fft_types[] = {
    NPY_CDOUBLE, NPY_DOUBLE, NPY_CDOUBLE,
    NPY_CFLOAT, NPY_FLOAT, NPY_CFLOAT,
    NPY_CLONGDOUBLE, NPY_LONGDOUBLE, NPY_CLONGDOUBLE
};
static void *const fft_data[] = {
    (void*)&fft_forward_data,
    (void*)&fft_forward_data,
    (void*)&fft_forward_data
};
static void *const ifft_data[] = {
    (void*)&fft_backward_data,
    (void*)&fft_backward_data,
    (void*)&fft_backward_data
};

static PyUFuncGenericFunction rfft_n_even_functions[] = {
    wrap_legacy_cpp_ufunc<rfft_n_even_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<rfft_n_even_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<rfft_n_even_loop<npy_longdouble>>
};
static PyUFuncGenericFunction rfft_n_odd_functions[] = {
    wrap_legacy_cpp_ufunc<rfft_n_odd_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<rfft_n_odd_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<rfft_n_odd_loop<npy_longdouble>>
};
static const char rfft_types[] = {
    NPY_DOUBLE, NPY_DOUBLE, NPY_CDOUBLE,
    NPY_FLOAT, NPY_FLOAT, NPY_CFLOAT,
    NPY_LONGDOUBLE, NPY_LONGDOUBLE, NPY_CLONGDOUBLE
};

static PyUFuncGenericFunction irfft_functions[] = {
    wrap_legacy_cpp_ufunc<irfft_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<irfft_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<irfft_loop<npy_longdouble>>
};
static const char irfft_types[] = {
    NPY_CDOUBLE, NPY_DOUBLE, NPY_DOUBLE,
    NPY_CFLOAT, NPY_FLOAT, NPY_FLOAT,
    NPY_CLONGDOUBLE, NPY_LONGDOUBLE, NPY_LONGDOUBLE
};

static int
add_gufuncs(PyObject *dictionary) {
    PyObject *f;

    f = PyUFunc_FromFuncAndDataAndSignature(
        fft_functions, fft_data, fft_types, 3, 2, 1, PyUFunc_None,
        "fft", "complex forward FFT\n", 0, "(n),()->(m)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "fft", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        fft_functions, ifft_data, fft_types, 3, 2, 1, PyUFunc_None,
        "ifft", "complex backward FFT\n", 0, "(m),()->(n)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "ifft", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        rfft_n_even_functions, NULL, rfft_types, 3, 2, 1, PyUFunc_None,
        "rfft_n_even", "real forward FFT for even n\n", 0, "(n),()->(m)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "rfft_n_even", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        rfft_n_odd_functions, NULL, rfft_types, 3, 2, 1, PyUFunc_None,
        "rfft_n_odd", "real forward FFT for odd n\n", 0, "(n),()->(m)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "rfft_n_odd", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        irfft_functions, NULL, irfft_types, 3, 2, 1, PyUFunc_None,
        "irfft", "real backward FFT\n", 0, "(m),()->(n)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "irfft", f);
    Py_DECREF(f);
    return 0;
}

static int module_loaded = 0;

static int
_admiral_umath_exec(PyObject *m)
{
    // https://docs.python.org/3/howto/isolating-extensions.html#opt-out-limiting-to-one-module-object-per-process
    if (module_loaded) {
        PyErr_SetString(PyExc_ImportError,
                        "cannot load module more than once per process");
        return -1;
    }
    module_loaded = 1;

    /* Import the array and ufunc objects */
    if (PyArray_ImportNumPyAPI() < 0) {
        return -1;
    }
    if (PyUFunc_ImportUFuncAPI() < 0) {
        return -1;
    }

    PyObject *d = PyModule_GetDict(m);
    if (add_gufuncs(d) < 0) {
        Py_DECREF(d);
        return -1;
    }

    return 0;
}

static struct PyModuleDef_Slot _admiral_umath_slots[] = {
    {Py_mod_exec, (void*)_admiral_umath_exec},
#if PY_VERSION_HEX >= 0x030c00f0  // Python 3.12+
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#endif
#if PY_VERSION_HEX >= 0x030d00f0 && (!defined(Py_LIMITED_API) || Py_LIMITED_API+0 >= 0x030d0000) // Python 3.13+
    // signal that this module supports running without an active GIL
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,  /* m_base */
    "_admiral_umath",      /* m_name */
    NULL,                   /* m_doc */
    0,                      /* m_size */
    NULL,                   /* m_methods */
    _admiral_umath_slots, /* m_slots */
};

PyMODINIT_FUNC PyInit__admiral_umath(void) {
    return PyModuleDef_Init(&moduledef);
}
