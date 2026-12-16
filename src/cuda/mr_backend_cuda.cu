/**
 * @file mr_backend_cuda.cu
 * @brief Backend identification, error-state hook and array-location check
 *        of the CUDA backend.
 *
 * @author Junzhou Chen (junzhou@chen.engineer)
 */

#include "mr_internal.cuh"

/**
 * @brief Reset the CUDA runtime's per-thread "last error".
 *
 * The library checks kernel launches with `cudaGetLastError`, which returns
 * the most recent error of *any* runtime call on the thread. A non-sticky
 * error that the caller already handled (for example an out-of-memory
 * `cudaMalloc` that CuPy's or MATLAB's allocator recovered from by freeing its
 * cache and retrying) would otherwise be reported as a launch failure of the
 * next library kernel. Sticky (context-corrupting) errors are unaffected: they
 * are reported again by the next runtime call.
 */
void mr_backend_clear_error(void) { (void)cudaGetLastError(); }

/* Documented in mr_internal.cuh. */
int mr_check_arrays(const char *fn, int dev, const mr_array_arg *args, int n)
{
    if (dev < 0) MR_CUDA_CHECK(cudaGetDevice(&dev));
    for (int i = 0; i < n; ++i) {
        if (args[i].ptr == NULL) continue;
        cudaPointerAttributes a;
        const cudaError_t e = cudaPointerGetAttributes(&a, args[i].ptr);
        if (e != cudaSuccess) {
            (void)cudaGetLastError(); /* not sticky; keep it out of later checks */
            MR_FAIL(MR_ERR_INVALID_ARG, "%s: cannot tell where %s lives: %s", fn,
                    args[i].name, cudaGetErrorString(e));
        }
        if (a.type == cudaMemoryTypeDevice && a.device != dev)
            MR_FAIL(MR_ERR_INVALID_ARG,
                    "%s: %s is on CUDA device %d, but this call runs on device %d; "
                    "allocate it there, or run on device %d", fn, args[i].name,
                    a.device, dev, a.device);
        if (a.type == cudaMemoryTypeUnregistered) {
            int pageable = 0;
            if (cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess,
                                       dev) != cudaSuccess)
                (void)cudaGetLastError();
            if (!pageable)
                MR_FAIL(MR_ERR_INVALID_ARG,
                        "%s: %s is host memory, which CUDA device %d cannot "
                        "access; pass an array in the device's memory", fn,
                        args[i].name, dev);
        }
    }
    return MR_SUCCESS;
}

/* Name of the backend compiled into this library ("cuda" here; the Metal
 * build defines its own), so bindings can tell which one they loaded. */
extern "C" const char *mr_backend(void) { return "cuda"; }
