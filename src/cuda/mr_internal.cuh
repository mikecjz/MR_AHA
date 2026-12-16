/**
 * @file mr_internal.cuh
 * @brief Internal helpers of the CUDA backend.
 *
 * Not part of the public API. Builds on the backend-independent
 * `src/common/mr_common.h` (error reporting, guard macros, ::mr_dims) and adds
 * thin RAII-free guard macros around the CUDA / cuFFT / cufinufft return codes
 * plus the `__host__ __device__` index helpers used by the kernels.
 *
 * @author Junzhou Chen (junzhou@chen.engineer)
 */

#ifndef MR_AHA_MR_INTERNAL_CUH
#define MR_AHA_MR_INTERNAL_CUH

#include "mr_common.h"

#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <cstdio>

/*
 * Error-propagation idiom of the backend
 * --------------------------------------
 * Every internal function returns an ::mr_status (`int`, 0 on success,
 * negative on failure) and reports the human-readable cause through the
 * thread-local message of ::mr_set_error / ::mr_last_error. The macros below
 * wrap one library call each: on failure they format a message naming the
 * call text (`#call`), the source location and the library's own error code
 * or string, then `return` the matching ::mr_status from the *enclosing*
 * function (through ::MR_FAIL). Consequences for the callers:
 *  - they may only be used in functions returning an `int` status;
 *  - they perform no cleanup: a function that owns resources at the point of
 *    failure either relies on its caller to release them (the operator keeps
 *    every handle in its ::mr_op_dev slots, freed by `mr_op_release`) or uses
 *    an explicit `cudaError_t ce` chain and releases before failing;
 *  - the `do { ... } while (0)` wrapper makes each macro a single statement,
 *    safe inside an un-braced `if`.
 */
/* ------------------------------------------------------------------------ */
/* CUDA / cuFFT / cufinufft error checks                                    */
/* ------------------------------------------------------------------------ */

/** @brief Evaluate a CUDA runtime call and bail out with ::MR_ERR_CUDA. */
#define MR_CUDA_CHECK(call)                                                    \
    do {                                                                       \
        cudaError_t mr_err_ = (call);                                          \
        if (mr_err_ != cudaSuccess)                                            \
            MR_FAIL(MR_ERR_CUDA, "%s failed at %s:%d: %s", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(mr_err_));                    \
    } while (0)

/** @brief Evaluate a cuFFT call and bail out with ::MR_ERR_CUFFT. */
#define MR_CUFFT_CHECK(call)                                                   \
    do {                                                                       \
        cufftResult mr_err_ = (call);                                          \
        if (mr_err_ != CUFFT_SUCCESS)                                          \
            MR_FAIL(MR_ERR_CUFFT, "%s failed at %s:%d: cuFFT code %d", #call,  \
                    __FILE__, __LINE__, (int)mr_err_);                         \
    } while (0)

/** @brief Evaluate a cufinufft call and bail out with ::MR_ERR_CUFINUFFT. */
#define MR_CUFINUFFT_CHECK(call)                                               \
    do {                                                                       \
        int mr_err_ = (call);                                                  \
        if (mr_err_ != 0)                                                      \
            MR_FAIL(MR_ERR_CUFINUFFT,                                          \
                    "%s failed at %s:%d: cufinufft code %d", #call, __FILE__,  \
                    __LINE__, mr_err_);                                        \
    } while (0)

/*
 * Kernel launches (`<<<...>>>`) return no status: configuration errors
 * (bad grid size, too much shared memory, missing image for the GPU
 * architecture) are only recorded as the runtime's (non-sticky) "last error".
 * MR_KERNEL_CHECK reads and clears it right after a launch. It does not
 * synchronize, so faults that happen *while* the kernel runs surface later,
 * at the next synchronizing call on that stream.
 */
/** @brief Check for a pending asynchronous kernel-launch error. */
#define MR_KERNEL_CHECK(name)                                                  \
    do {                                                                       \
        cudaError_t mr_err_ = cudaGetLastError();                              \
        if (mr_err_ != cudaSuccess)                                            \
            MR_FAIL(MR_ERR_CUDA, "kernel %s failed to launch at %s:%d: %s",    \
                    name, __FILE__, __LINE__, cudaGetErrorString(mr_err_));    \
    } while (0)

/*
 * Index conventions used by the helpers below
 * -------------------------------------------
 * The public arrays (`phi2_toep`, masks, images) are stored in *centered*
 * order: index k of an axis of extent M stands for the signed coordinate
 * k - floor(M/2), so the DC term sits in the middle. cuFFT works in *natural*
 * (FFT) order, where index j stands for coordinate j for j < M - floor(M/2)
 * and j - M otherwise. Converting indices on the fly with these helpers is
 * what lets the kernels skip explicit fftshift / ifftshift passes. Both
 * mappings are cyclic shifts by c = floor(M/2) and are each other's inverse
 * for every M (odd or even); the single conditional add / subtract replaces
 * a modulo, which is expensive on the GPU.
 */
/* ------------------------------------------------------------------------ */
/* Small device-side utilities                                              */
/* ------------------------------------------------------------------------ */

/**
 * @brief Map a centered index to the corresponding natural (FFT-order) index.
 *
 * A centered index @p k in `[0, M)` denotes frequency/position `k - floor(M/2)`;
 * the natural index of that frequency is `(k - floor(M/2)) mod M`.
 *
 * @param[in] k Centered index.
 * @param[in] M Extent of the axis.
 * @param[in] c `floor(M/2)`, pre-computed by the host.
 * @return Natural index in `[0, M)`.
 */
__host__ __device__ __forceinline__ int mr_cent2nat(int k, int M, int c)
{
    /* j in [-c, M - c); wrap the negative coordinates to the top of the
     * natural-order axis. */
    int j = k - c;
    return (j < 0) ? (j + M) : j;
}

/**
 * @brief Map a natural (FFT-order) index to the corresponding centered index.
 * @param[in] j Natural index.
 * @param[in] M Extent of the axis.
 * @param[in] c `floor(M/2)`, pre-computed by the host.
 * @return Centered index in `[0, M)`.
 */
__host__ __device__ __forceinline__ int mr_nat2cent(int j, int M, int c)
{
    /* k in [c, M + c); wrap the overflow back to the bottom. */
    int k = j + c;
    return (k >= M) ? (k - M) : k;
}

/**
 * @brief Packed offset of a stored triangular element, plus a conjugate flag.
 *
 * Resolves @f$A_{ij}@f$ of the Hermitian block from the stored triangle. When
 * `(i, j)` lies outside the stored triangle, the transposed element is
 * addressed instead and @p conj_out is set, so the caller must conjugate.
 *
 * @param[in]  i         Row index, `0 <= i < L`.
 * @param[in]  j         Column index, `0 <= j < L`.
 * @param[in]  L         Rank.
 * @param[in]  tri_upper Non-zero when the upper triangle is stored.
 * @param[out] conj_out  Set to 1 when the caller must conjugate, else 0.
 * @return Offset along the `(L^2+L)/2` axis of `phi2_toep`.
 */
__host__ __device__ __forceinline__ int mr_tri_offset(int i, int j, int L,
                                                      int tri_upper,
                                                      int *conj_out)
{
    /* Packed storage of one Hermitian L x L block (A_ji = conj(A_ij)): only
     * one triangle, including the diagonal, is kept, column by column
     * (column-major packing, as ::mr_triangulation documents). A request for
     * an element of the other triangle is answered with its mirror image,
     * whose conjugate is the requested value; diagonal elements are never
     * conjugated. */
    int r = i, c = j, cj = 0;
    if (tri_upper) {
        /* Stored elements satisfy r <= c. */
        if (r > c) { int t = r; r = c; c = t; cj = 1; }
        *conj_out = cj;
        /* Upper, column-major: columns 0..c-1 hold 1 + 2 + ... + c =
         * c(c+1)/2 entries, and row r is the r-th entry of column c. */
        return c * (c + 1) / 2 + r;
    }
    /* Lower triangle: stored elements satisfy r >= c. */
    if (r < c) { int t = r; r = c; c = t; cj = 1; }
    *conj_out = cj;
    /* Lower, column-major: column k holds rows k..L-1 (L - k entries), so
     * columns 0..c-1 hold sum_{k<c} (L - k) = cL - c(c-1)/2 entries, and row
     * r is the (r - c)-th entry of column c. */
    return c * L - c * (c - 1) / 2 + (r - c);
}

/*
 * The functions below are implemented in different translation units of the
 * CUDA backend (mr_calc_toep.cu, mr_toep_mgpu.cu, mr_op.cu, mr_aha.cu,
 * mr_nufft_op.cu) and are declared here so that they can call each other
 * without being exported. They follow the conventions of the public API
 * (::mr_status return codes, ::mr_last_error messages, device pointers in
 * the ::mr_complex / column-major layouts of include/mr_aha/mr_aha.h) but,
 * unlike the public entry points, most of them neither clear the previous
 * error nor restore the caller's current device: that is the job of the
 * public wrapper that calls them.
 */
/* ------------------------------------------------------------------------ */
/* Internal entry points shared between translation units                   */
/* ------------------------------------------------------------------------ */

/**
 * @brief Make @p cfg's device current, remembering the caller's device.
 *
 * A ::mr_config::gpu_device_id of -1 means "leave the current device alone",
 * which is what MATLAB gpuArray and CuPy callers want.
 *
 * @param[in]  cfg  Configuration carrying the requested device.
 * @param[out] prev Receives the previously current device, or -1 if unchanged.
 * @return ::MR_SUCCESS or ::MR_ERR_CUDA.
 */
int mr_toep_push_device(const mr_config *cfg, int *prev);

/** @brief One array argument of a public entry point, for
 *         ::mr_check_arrays: its parameter name and the caller's pointer. */
struct mr_array_arg {
    const char *name; /**< Parameter name, used in the diagnostic.     */
    const void *ptr;  /**< The caller's pointer; NULL is skipped.       */
};

/**
 * @brief Check that the caller's arrays live on the device a call runs on.
 *
 * Asks the driver where each pointer lives (`cudaPointerGetAttributes`, a
 * host-side query that does not synchronize). Memory of device @p dev passes;
 * memory of another device fails, because a kernel launched on @p dev would
 * read it with an illegal address and abort the process. Managed memory and
 * page-locked host memory pass (every device can address them), and so does
 * pageable host memory on a device with pageable-memory access (HMM / ATS);
 * other host memory fails. NULL entries are skipped: the callers check the
 * required arguments for NULL first.
 *
 * @param[in] fn   Public entry point, used in the diagnostic.
 * @param[in] dev  CUDA ordinal the call runs on, or -1 for the current device.
 * @param[in] args The array arguments.
 * @param[in] n    Number of entries of @p args.
 * @return ::MR_SUCCESS, ::MR_ERR_INVALID_ARG naming the first array that is
 *         elsewhere and both devices, or ::MR_ERR_CUDA if the current device
 *         cannot be queried.
 */
int mr_check_arrays(const char *fn, int dev, const mr_array_arg *args, int n);

/**
 * @brief Body of ::mr_calc_toep without argument checking or device switching.
 *
 * Shared with the operator object (`mr_op.cu`), which computes the kernel of a
 * single-device Toeplitz operator with it. The caller must have validated
 * @p cfg and made the target device current.
 *
 * @param[in]  cfg         Validated configuration.
 * @param[in]  d_phi2      Gram blocks, see ::mr_calc_toep.
 * @param[in]  d_traj      Trajectory, see ::mr_calc_toep.
 * @param[in]  Ntrajs      Number of trajectories.
 * @param[in]  Nkx         Samples per trajectory.
 * @param[in]  d_mask      Mask, or NULL when not masked.
 * @param[out] d_phi2_toep Output, see ::mr_calc_toep.
 * @return ::MR_SUCCESS or a negative ::mr_status.
 */
int mr_calc_toep_impl(const mr_config *cfg, const mr_complex *d_phi2,
                      const float *d_traj, int64_t Ntrajs, int64_t Nkx,
                      const int64_t *d_mask, mr_complex *d_phi2_toep);

/* ------------------------------------------------------------------------ */
/* calc_toep context: compute any range of components on one device         */
/* ------------------------------------------------------------------------ */

/**
 * @brief Opaque per-device state of the Toeplitz pre-computation.
 *
 * ::mr_calc_toep evaluates the @f$(L^2+L)/2@f$ packed triangular components
 * of `phi2_toep` independently of one another (one type-1 NUFFT, one centered
 * inverse FFT and one scaling each). A context holds everything that does not
 * depend on *which* components are evaluated (packed Gram blocks, chunk
 * buffers, cufinufft and cuFFT plans), so that ::mr_toep_ctx_run can evaluate
 * any range of components, any number of times, into any destination. The
 * multi-GPU pre-computation (`mr_toep_mgpu.cu`) gives each device its own
 * context and range; the single-GPU ::mr_calc_toep runs one context over all
 * components.
 */
struct mr_toep_ctx;

/**
 * @brief Callback of ::mr_toep_ctx_run, invoked on the host after the work of
 *        each chunk has been *issued* (not completed) on the context's stream.
 *
 * Work the callback enqueues behind an event recorded on that stream sees the
 * chunk's components in their final place, which is how the multi-GPU
 * pre-computation overlaps the transfer of finished chunks with the
 * computation of the next ones.
 *
 * @param[in] user Opaque pointer given to ::mr_toep_ctx_run.
 * @param[in] t0   First component of the chunk.
 * @param[in] n    Number of components of the chunk.
 * @return ::MR_SUCCESS, or a negative ::mr_status that aborts the run.
 */
typedef int (*mr_toep_chunk_fn)(void *user, int64_t t0, int64_t n);

/**
 * @brief Create a calc_toep context on the current device.
 *
 * Packs the Gram blocks of all components (asynchronously, on
 * ::mr_config::stream), sizes the chunks against ::mr_config::mem_fraction
 * of the device memory free *now* (allocate any large persistent output
 * first), allocates the chunk buffers and plans cufinufft (on the current
 * device, or ::mr_config::gpu_device_id when set) and cuFFT.
 *
 * @param[in]  cfg       Validated configuration; copied. Its stream and
 *                       device are used for all work of the context.
 * @param[in]  d_phi2    Gram blocks, see ::mr_calc_toep. Only read by work
 *                       issued here; may be released once the stream has
 *                       passed this call.
 * @param[in]  d_traj    Trajectory, see ::mr_calc_toep. cufinufft keeps the
 *                       pointer: it must stay valid until
 *                       ::mr_toep_ctx_destroy.
 * @param[in]  Ntrajs    Number of trajectories.
 * @param[in]  Nkx       Samples per trajectory.
 * @param[in]  max_chunk Upper bound on the components per chunk, or 0 for
 *                       none. More, smaller chunks let a caller start
 *                       transferring earlier.
 * @param[out] ctx_out   Receives the context; NULL on failure.
 * @return ::MR_SUCCESS or a negative ::mr_status.
 */
int mr_toep_ctx_create(const mr_config *cfg, const mr_complex *d_phi2,
                       const float *d_traj, int64_t Ntrajs, int64_t Nkx,
                       int64_t max_chunk, mr_toep_ctx **ctx_out);

/** @brief Components per chunk chosen by ::mr_toep_ctx_create. */
int mr_toep_ctx_chunk(const mr_toep_ctx *ctx);

/**
 * @brief Evaluate components `[t_begin, t_end)` of `phi2_toep`.
 *
 * Asynchronous on the context's stream unless @p ms_out is given. Component
 * @f$t@f$ is written to slab @f$t - t_{out0}@f$ of @p d_out, a slab being
 * `Mx*My*Mz` elements (unmasked) or ::mr_config::num_masked elements
 * (masked). With @p t_out0 = 0, @p d_out is the whole kernel; with
 * @p t_out0 = @p t_begin, a buffer holding only this range.
 *
 * @param[in,out] ctx      Context from ::mr_toep_ctx_create (current device
 *                         must be its device).
 * @param[in]     d_mask   Mask on the context's device, or NULL unmasked.
 * @param[in]     t_begin  First component.
 * @param[in]     t_end    One past the last component, `<= (L^2+L)/2`.
 * @param[out]    d_out    Destination, see above.
 * @param[in]     t_out0   Component held by slab 0 of @p d_out,
 *                         `<= t_begin`.
 * @param[in]     on_chunk Optional callback after each chunk, or NULL.
 * @param[in]     user     Passed to @p on_chunk.
 * @param[out]    ms_out   Optional: when non-NULL, the call waits for the
 *                         range to complete and stores its GPU time in
 *                         milliseconds (from the first to the last chunk,
 *                         i.e. without the planning of the context).
 * @return ::MR_SUCCESS or a negative ::mr_status.
 */
int mr_toep_ctx_run(mr_toep_ctx *ctx, const int64_t *d_mask, int64_t t_begin,
                    int64_t t_end, mr_complex *d_out, int64_t t_out0,
                    mr_toep_chunk_fn on_chunk, void *user, float *ms_out);

/**
 * @brief Wait for the context's stream, then free everything it holds.
 * @param[in] ctx Context, or NULL (no-op). Current device: its device.
 * @return ::MR_SUCCESS, or ::MR_ERR_CUDA when the synchronization reported
 *         an error (the context is freed regardless).
 */
int mr_toep_ctx_destroy(mr_toep_ctx *ctx);

/* ------------------------------------------------------------------------ */
/* Multi-GPU helpers shared between translation units                       */
/* ------------------------------------------------------------------------ */

/**
 * @brief Enable direct peer access between devices @p a and @p b in both
 *        directions, when the hardware allows it. Changes the current device.
 * @return 1 when both directions are enabled, else 0 (copies between the two
 *         are then staged through the host by the CUDA runtime).
 */
int mr_enable_peer(int a, int b);

/** @brief How the multi-GPU pre-computation of `phi2_toep` distributes the
 *         components (internal form of the public ::mr_toep_dist; see
 *         ::mr_toep_distribute and ::mr_toep_dist_resolve). */
enum mr_tdist_mode {
    MR_TDIST_AUTO      = 0, /**< Cost model: exchange or self.          */
    MR_TDIST_EXCHANGE  = 1, /**< Every component computed once, then
                                 copied to every device that needs it
                                 (::MR_TOEP_DIST_SPLIT).                */
    MR_TDIST_SELF      = 2, /**< Every device that needs the whole
                                 kernel computes it itself; helpers
                                 drop out after the pilot
                                 (::MR_TOEP_DIST_REPLICATE).            */
    MR_TDIST_ALONE     = 3  /**< Not a mode of ::mr_toep_distribute: the
                                 primary computes the kernel with
                                 ::mr_calc_toep_impl and the operator
                                 copies it (::MR_TOEP_DIST_BROADCAST).  */
};

/** @brief One device taking part in ::mr_toep_distribute. */
struct mr_toep_dist_dev {
    int         dev;    /**< CUDA ordinal.                                   */
    mr_complex *d_full; /**< Whole-kernel destination on this device (a
                             *receiver*), or NULL for a *helper*, which only
                             computes components for the receivers.          */
};

/** @brief What ::mr_toep_distribute did (for reports and the plan's info). */
struct mr_toep_dist_report {
    int    n_devices;     /**< Devices that computed components.            */
    int    mode;          /**< ::MR_TDIST_EXCHANGE or ::MR_TDIST_SELF
                               (what was run, after `auto`).               */
    double entry_ms;      /**< Measured GPU time of one component (slowest
                               device's pilot), ms.                        */
    double gather_gbs;    /**< Measured concurrent receive bandwidth per
                               receiver, GB/s (0: not measured).           */
    double t_exchange_ms; /**< Cost-model estimate of the exchange, ms.     */
    double t_self_ms;     /**< Cost-model estimate of self, ms.             */
    double total_ms;      /**< Wall time of ::mr_toep_distribute, ms.       */
    double probe_ms;      /**< Wall time of the bandwidth probe, ms.        */
    double phase1_ms;     /**< Wall time of setup + pilot, ms.              */
    double phase2_ms;     /**< Wall time of exchange / self, ms.            */
    double cleanup_ms;    /**< Wall time of freeing the transients, ms.     */
};

/**
 * @brief Compute `phi2_toep` with several devices (see `mr_toep_mgpu.cu`).
 *
 * The components are split into contiguous, nearly equal ranges, one per
 * device. Every device computes the first chunk of its range (the *pilot*,
 * timed); then the cost model (or @p mode) decides between
 *  - ::MR_TDIST_EXCHANGE: every device computes the rest of its range and
 *    copies each finished chunk to every receiver, so every receiver ends
 *    with the whole kernel and every component was computed exactly once;
 *  - ::MR_TDIST_SELF: every receiver computes all the components it does
 *    not have yet itself (no transfer); helpers stop after the pilot.
 *
 * Synchronous: returns when every receiver holds the whole kernel. One host
 * thread per device; the caller's thread only waits.
 *
 * @param[in]  cfg     Validated configuration. ::mr_config::stream (primary
 *                     device) is synchronized first, so inputs produced on it
 *                     are complete.
 * @param[in]  devs    Devices; `devs[0]` is the primary, which holds the
 *                     inputs, and must be a receiver. No duplicates.
 * @param[in]  G       Number of devices, `1 <= G <= MR_OP_MAX_DEVICES`.
 * @param[in]  d_phi2  Gram blocks on the primary device.
 * @param[in]  d_traj  Trajectory on the primary device.
 * @param[in]  Ntrajs  Number of trajectories.
 * @param[in]  Nkx     Samples per trajectory.
 * @param[in]  d_mask  Mask on the primary device, or NULL.
 * @param[in]  mode    ::mr_toep_dist_mode (`AUTO` for the cost model).
 * @param[out] report  Optional report, or NULL.
 * @return ::MR_SUCCESS or a negative ::mr_status; an error on another device
 *         names its ordinal in ::mr_last_error. The current device is
 *         changed.
 */
int mr_toep_distribute(const mr_config *cfg, const mr_toep_dist_dev *devs, int G,
                       const mr_complex *d_phi2, const float *d_traj,
                       int64_t Ntrajs, int64_t Nkx, const int64_t *d_mask,
                       int mode, mr_toep_dist_report *report);

/**
 * @brief Build the device list of an operator: the primary device first
 *        (::mr_config::gpu_device_id, or the current device when -1), then
 *        @p devices in order, without duplicates.
 * @param[in]  who         Function name for diagnostics.
 * @param[in]  cfg         Configuration.
 * @param[in]  devices     Requested CUDA ordinals, or NULL.
 * @param[in]  n_devices   Length of @p devices. With @p devices NULL: 0 for
 *                         the primary only, ::MR_OP_ALL_DEVICES for every
 *                         visible device (the first ::MR_OP_MAX_DEVICES).
 * @param[out] cand        Receives up to ::MR_OP_MAX_DEVICES ordinals.
 * @param[out] G_out       Number of entries of @p cand.
 * @param[out] primary_out The primary device.
 * @return ::MR_SUCCESS, ::MR_ERR_INVALID_ARG or ::MR_ERR_CUDA.
 */
int mr_op_candidates(const char *who, const mr_config *cfg, const int *devices,
                     int n_devices, int *cand, int *G_out, int *primary_out);

/**
 * @brief Resolve the kernel distribution of a Toeplitz operator.
 *
 * The environment variable `MR_AHA_TOEP_SPLIT`
 * (`auto|split|replicate|broadcast`, `off` = `broadcast`) overrides
 * @p requested when set and non-empty; any other value is an error.
 *
 * @param[in]  requested ::mr_toep_dist from the options.
 * @param[out] mode_out  The ::mr_tdist_mode to run.
 * @return ::MR_SUCCESS or ::MR_ERR_INVALID_ARG (unknown value).
 */
int mr_toep_dist_resolve(int requested, int *mode_out);

/**
 * @brief Coils per group chosen by a single-GPU plan (see
 *        ::mr_aha_plan_create); used by the multi-GPU plan's report.
 * @param[in] plan A valid plan.
 * @return The group size (>= 1).
 */
int mr_aha_plan_group(mr_aha_plan plan);

/**
 * @brief ::mr_aha_plan_execute without the argument and array-location
 *        checks, for the operator object, whose arrays are on the plan's
 *        device by construction.
 */
int mr_aha_plan_run(mr_aha_plan plan, const mr_complex *d_x,
                    const mr_complex *d_SEs, const mr_complex *d_phi2_toep,
                    const int64_t *d_mask, mr_complex *d_AhAx);

/**
 * @brief Free only the host structure of a single-GPU plan whose device
 *        context was destroyed (its cuFFT plans and buffers went with the
 *        context and must not be touched); used by the operator.
 * @param[in] plan A plan, or NULL.
 */
void mr_aha_plan_forget(mr_aha_plan plan);

/* ------------------------------------------------------------------------ */
/* NUFFT engine of the operator (mr_nufft_op.cu)                            */
/* ------------------------------------------------------------------------ */

/**
 * @brief Opaque per-device state of the ::MR_OP_NUFFT method: cufinufft
 *        type-2 / type-1 plans, the reordered trajectory and Gram blocks,
 *        cuBLAS and the work buffers of one coil (see `mr_nufft_op.cu`).
 */
struct mr_nufft_eng;

/**
 * @brief Create a NUFFT engine on device ::mr_config::gpu_device_id.
 *
 * The current device must be that device. @p d_phi2 and @p d_traj may live
 * on another device (@p src_dev, the operator's primary); they are copied in
 * and reordered, and need not outlive the call.
 *
 * @param[in]  cfg        Configuration of this device's share:
 *                        ::mr_config::n_coils is its number of coils,
 *                        ::mr_config::gpu_device_id its ordinal (>= 0) and
 *                        ::mr_config::stream its stream. Must not be masked.
 * @param[in]  d_phi2     Gram blocks, see ::mr_calc_toep.
 * @param[in]  d_traj     Trajectory, see ::mr_calc_toep.
 * @param[in]  src_dev    Device holding @p d_phi2 and @p d_traj.
 * @param[in]  Ntrajs     Number of readouts.
 * @param[in]  Nkx        Samples per readout.
 * @param[in]  upsampfac  cufinufft upsampling factor (<= 0: 2.0).
 * @param[in]  gpu_method cufinufft `gpu_method` (<= 0: cufinufft's default).
 * @param[out] out        Receives the engine; NULL on failure.
 * @return ::MR_SUCCESS or a negative ::mr_status.
 */
int mr_nufft_eng_create(const mr_config *cfg, const mr_complex *d_phi2,
                        const float *d_traj, int src_dev, int64_t Ntrajs, int64_t Nkx,
                        double upsampfac, int gpu_method, mr_nufft_eng **out);

/**
 * @brief Apply the engine's coils: `d_out = sum_c S_c^H F+ B F- S_c d_x`.
 *
 * Asynchronous on the engine's stream; the current device must be the
 * engine's.
 *
 * @param[in,out] e     Engine.
 * @param[in]     d_x   Spatial coefficients on the engine's device.
 * @param[in]     d_SEs The engine's ::mr_config::n_coils maps, consecutive.
 * @param[out]    d_out Output, fully overwritten.
 * @return ::MR_SUCCESS or a negative ::mr_status.
 */
int mr_nufft_eng_execute(mr_nufft_eng *e, const mr_complex *d_x,
                         const mr_complex *d_SEs, mr_complex *d_out);

/**
 * @brief Release an engine.
 * @param[in] e     Engine, or NULL (no-op).
 * @param[in] alive Zero when the device's context was destroyed (reset): the
 *                  device handles are then dropped without being used.
 */
void mr_nufft_eng_destroy(mr_nufft_eng *e, int alive);

#endif /* MR_AHA_MR_INTERNAL_CUH */
