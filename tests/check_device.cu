/**
 * @file check_device.cu
 * @brief C test of the array-location checks of the CUDA backend.
 *
 * Every public entry point that takes device arrays must refuse arrays that
 * live on another GPU than the one the call runs on (::mr_config::gpu_device_id,
 * or the current device when it is -1; the plan's or operator's device for
 * ::mr_aha_plan_execute and ::mr_op_execute), and host memory the GPU cannot
 * access. It returns ::MR_ERR_INVALID_ARG with both devices named in
 * ::mr_last_error, launches nothing and leaves the caller's current device
 * unchanged. Before these checks such calls aborted the process with an
 * illegal-address error.
 *
 * Uses CUDA devices 0 and 1 (set `CUDA_VISIBLE_DEVICES` to choose them) and
 * exits with 77, which CTest reports as skipped, when fewer than two are
 * visible. Build with `-DMR_AHA_BUILD_TESTS=ON` and run with `ctest`.
 *
 * @author Junzhou Chen (junzhou@chen.engineer)
 */

#include "mr_aha/mr_aha.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/** @brief Exit code CTest reports as "skipped" (SKIP_RETURN_CODE). */
#define SKIP_CODE 77

/** @brief Problem size: a 2D image of N x N, rank L, NC coils, NT spokes of
 *         NK samples. Small, so the test runs on a busy GPU. */
static const int N = 16, L = 2, NC = 2;
static const int64_t NT = 8, NK = 16;

static int g_failures = 0; /**< Failed checks. */
static int g_checks = 0;   /**< Checks run.    */

/** @brief The arrays of one problem, all on one device. */
struct arrays {
    int         dev;
    float      *traj;   /**< [NT, NK, 2], zeros (valid coordinates). */
    mr_complex *phi2;   /**< [NT, L, L]. */
    mr_complex *SEs;    /**< [N, N, NC]. */
    mr_complex *x;      /**< [N, N, L]. */
    mr_complex *out;    /**< like x. */
    mr_complex *toep;   /**< phi2_toep, unmasked. */
    mr_complex *psf;    /**< one point-spread function [Mx, My]. */
    int64_t    *mask;   /**< mr_pad_size entries. */
};

/** @brief Allocate and zero one set of arrays on @p dev. */
static void alloc_arrays(arrays *a, int dev, const mr_config *cfg)
{
    a->dev = dev;
    cudaSetDevice(dev);
    const size_t c = sizeof(mr_complex);
    cudaMalloc((void **)&a->traj, NT * NK * 2 * sizeof(float));
    cudaMalloc((void **)&a->phi2, NT * L * L * c);
    cudaMalloc((void **)&a->SEs, mr_se_size(cfg) * c);
    cudaMalloc((void **)&a->x, mr_x_size(cfg) * c);
    cudaMalloc((void **)&a->out, mr_x_size(cfg) * c);
    cudaMalloc((void **)&a->toep, mr_phi2_toep_size(cfg) * c);
    cudaMalloc((void **)&a->psf, mr_pad_size(cfg) * c);
    cudaMalloc((void **)&a->mask, mr_pad_size(cfg) * sizeof(int64_t));
    cudaMemset(a->traj, 0, NT * NK * 2 * sizeof(float));
    cudaMemset(a->phi2, 0, NT * L * L * c);
    cudaMemset(a->SEs, 0, mr_se_size(cfg) * c);
    cudaMemset(a->x, 0, mr_x_size(cfg) * c);
    cudaMemset(a->toep, 0, mr_phi2_toep_size(cfg) * c);
    cudaMemset(a->psf, 0, mr_pad_size(cfg) * c);
    cudaDeviceSynchronize();
}

/** @brief Free the arrays of alloc_arrays. */
static void free_arrays(arrays *a)
{
    cudaSetDevice(a->dev);
    cudaFree(a->traj); cudaFree(a->phi2); cudaFree(a->SEs); cudaFree(a->x);
    cudaFree(a->out);  cudaFree(a->toep); cudaFree(a->psf); cudaFree(a->mask);
}

/** @brief The caller's current CUDA device. */
static int current_device(void)
{
    int d = -1;
    cudaGetDevice(&d);
    return d;
}

/**
 * @brief Expect a rejected call: ::MR_ERR_INVALID_ARG, a message containing
 *        @p want1 and (unless NULL) @p want2, no pending CUDA error, and the
 *        caller's device @p cur still current.
 */
static void expect_reject(const char *what, int rc, const char *want1,
                          const char *want2, int cur)
{
    ++g_checks;
    const char *msg = mr_last_error();
    const int ok = rc == MR_ERR_INVALID_ARG && std::strstr(msg, want1) &&
                   (!want2 || std::strstr(msg, want2)) && current_device() == cur &&
                   cudaPeekAtLastError() == cudaSuccess;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL  %s: rc = %d (%s), current device %d (want %d), "
                    "message \"%s\"\n", what, rc, mr_status_string(rc),
                    current_device(), cur, msg);
    } else {
        std::printf("ok    %s: %s\n", what, msg);
    }
}

/** @brief Expect a successful call that leaves @p cur current. */
static void expect_ok(const char *what, int rc, int cur)
{
    ++g_checks;
    if (rc != MR_SUCCESS || current_device() != cur) {
        ++g_failures;
        std::printf("FAIL  %s: rc = %d (%s: %s), current device %d (want %d)\n",
                    what, rc, mr_status_string(rc), mr_last_error(),
                    current_device(), cur);
    } else {
        std::printf("ok    %s\n", what);
    }
}

/**
 * @brief Entry point.
 * @return 0 when every check passes, 1 otherwise, 77 when skipped.
 */
int main(void)
{
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("check_device: needs two visible CUDA devices, found %d; "
                    "skipped\n", n_dev);
        return SKIP_CODE;
    }

    mr_config cfg;
    mr_config_defaults(&cfg, MR_TRAJ_2D);
    cfg.n_dim[0] = cfg.n_dim[1] = N;
    cfg.phi2_dim[0] = cfg.phi2_dim[1] = 2 * N;
    cfg.L = L;
    cfg.n_coils = NC;
    if (mr_config_validate(&cfg) != MR_SUCCESS) {
        std::printf("invalid test configuration: %s\n", mr_last_error());
        return EXIT_FAILURE;
    }

    /* A = device 0 is the caller's current device throughout; the arrays of
     * set b live on device 1. */
    arrays a, b;
    alloc_arrays(&a, 0, &cfg);
    alloc_arrays(&b, 1, &cfg);
    cudaSetDevice(0);
    int64_t n_kept = 0;
    std::vector<mr_complex> host_x(mr_x_size(&cfg));
    mr_complex *h = host_x.data(); /* pageable host memory */

    /* ---- 1. gpu_device_id = -1 (device 0, current), arrays on device 1 ---- */
    cfg.gpu_device_id = -1;
    expect_reject("calc_mask, traj on device 1",
                  mr_calc_mask(&cfg, b.traj, NT, NK, a.mask, &n_kept),
                  "d_traj is on CUDA device 1", "runs on device 0", 0);
    expect_reject("calc_mask, mask on device 1",
                  mr_calc_mask(&cfg, a.traj, NT, NK, b.mask, &n_kept),
                  "d_mask is on CUDA device 1", "runs on device 0", 0);
    expect_reject("calc_toep, inputs on device 1",
                  mr_calc_toep(&cfg, b.phi2, b.traj, NT, NK, NULL, a.toep),
                  "d_phi2 is on CUDA device 1", "runs on device 0", 0);
    expect_reject("calc_toep, output on device 1",
                  mr_calc_toep(&cfg, a.phi2, a.traj, NT, NK, NULL, b.toep),
                  "d_phi2_toep is on CUDA device 1", "runs on device 0", 0);
    expect_reject("calc_toep_from_psf, psf on device 1",
                  mr_calc_toep_from_psf(&cfg, b.psf, 0, 1, NULL, a.toep),
                  "d_psf is on CUDA device 1", "runs on device 0", 0);
    expect_reject("aha_toeplitz, SEs on device 1",
                  mr_aha_toeplitz(&cfg, a.x, b.SEs, a.toep, NULL, a.out),
                  "d_SEs is on CUDA device 1", "runs on device 0", 0);
    expect_reject("aha_toeplitz, output on device 1",
                  mr_aha_toeplitz(&cfg, a.x, a.SEs, a.toep, NULL, b.out),
                  "d_AhAx is on CUDA device 1", "runs on device 0", 0);

    mr_op op = NULL;
    mr_op_inputs in;
    std::memset(&in, 0, sizeof(in));
    in.d_SEs = b.SEs; in.d_phi2 = a.phi2; in.d_traj = a.traj;
    in.Ntrajs = NT; in.Nkx = NK;
    expect_reject("op_create (Toeplitz), SEs on device 1",
                  mr_op_create(&cfg, &in, NULL, &op), "in->d_SEs is on CUDA device 1",
                  "runs on device 0", 0);
    mr_op_options nopt;
    mr_op_options_defaults(&nopt);
    nopt.method = MR_OP_NUFFT;
    in.d_SEs = a.SEs; in.d_traj = b.traj;
    expect_reject("op_create (NUFFT), traj on device 1",
                  mr_op_create(&cfg, &in, &nopt, &op), "in->d_traj is on CUDA device 1",
                  "runs on device 0", 0);

    /* ---- 2. gpu_device_id = 1 while device 0 is current ------------------ */
    cfg.gpu_device_id = 1;
    expect_reject("calc_toep on device 1, inputs on device 0",
                  mr_calc_toep(&cfg, a.phi2, a.traj, NT, NK, NULL, b.toep),
                  "d_phi2 is on CUDA device 0", "runs on device 1", 0);
    expect_reject("calc_toep on device 1, output on device 0",
                  mr_calc_toep(&cfg, b.phi2, b.traj, NT, NK, NULL, a.toep),
                  "d_phi2_toep is on CUDA device 0", "runs on device 1", 0);
    expect_reject("aha_toeplitz on device 1, x on device 0",
                  mr_aha_toeplitz(&cfg, a.x, b.SEs, b.toep, NULL, b.out),
                  "d_x is on CUDA device 0", "runs on device 1", 0);
    in.d_SEs = a.SEs; in.d_phi2 = b.phi2; in.d_traj = b.traj;
    expect_reject("op_create on device 1, SEs on device 0",
                  mr_op_create(&cfg, &in, NULL, &op), "in->d_SEs is on CUDA device 0",
                  "runs on device 1", 0);

    /* Correct-device calls on device 1 while device 0 is current succeed and
     * leave device 0 current. */
    expect_ok("calc_mask on device 1",
              mr_calc_mask(&cfg, b.traj, NT, NK, b.mask, &n_kept), 0);
    expect_ok("calc_toep on device 1",
              mr_calc_toep(&cfg, b.phi2, b.traj, NT, NK, NULL, b.toep), 0);
    expect_ok("calc_toep_from_psf on device 1",
              mr_calc_toep_from_psf(&cfg, b.psf, 0, 1, NULL, b.toep), 0);
    expect_ok("aha_toeplitz on device 1",
              mr_aha_toeplitz(&cfg, b.x, b.SEs, b.toep, NULL, b.out), 0);

    /* ---- 3. A plan is bound to its device, also when created with -1 ------ */
    cfg.gpu_device_id = -1;
    cudaSetDevice(1);
    mr_aha_plan plan = NULL;
    expect_ok("plan_create with -1 on device 1", mr_aha_plan_create(&cfg, &plan), 1);
    cudaSetDevice(0);
    expect_ok("plan_execute, device 0 current, arrays on device 1",
              mr_aha_plan_execute(plan, b.x, b.SEs, b.toep, NULL, b.out), 0);
    expect_reject("plan_execute, x on device 0",
                  mr_aha_plan_execute(plan, a.x, b.SEs, b.toep, NULL, b.out),
                  "d_x is on CUDA device 0", "runs on device 1", 0);
    expect_reject("plan_execute, x in host memory",
                  mr_aha_plan_execute(plan, h, b.SEs, b.toep, NULL, b.out),
                  "d_x is host memory", "device 1", 0);
    expect_ok("plan_destroy", mr_aha_plan_destroy(plan), 0);

    /* ---- 4. An operator is bound to its primary device ------------------- */
    cfg.gpu_device_id = 1;
    in.d_SEs = b.SEs; in.d_phi2 = b.phi2; in.d_traj = b.traj;
    expect_ok("op_create on device 1", mr_op_create(&cfg, &in, NULL, &op), 0);
    expect_ok("op_execute, arrays on device 1", mr_op_execute(op, b.x, b.out), 0);
    expect_reject("op_execute, x on device 0", mr_op_execute(op, a.x, b.out),
                  "d_x is on CUDA device 0", "runs on device 1", 0);
    expect_reject("op_execute, output on device 0", mr_op_execute(op, b.x, a.out),
                  "d_AhAx is on CUDA device 0", "runs on device 1", 0);
    expect_reject("op_execute, x in host memory", mr_op_execute(op, h, b.out),
                  "d_x is host memory", "device 1", 0);
    expect_ok("op_destroy", mr_op_destroy(op), 0);

    /* The rejected calls launched nothing, so both devices are healthy. */
    ++g_checks;
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            ++g_failures;
            std::printf("FAIL  device %d reports an error after the checks\n", d);
        }
    }
    free_arrays(&a);
    free_arrays(&b);
    std::printf("check_device: %d of %d checks passed\n", g_checks - g_failures,
                g_checks);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
