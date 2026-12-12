"""High-level, CuPy-friendly interface to MR_AHA.

MR_AHA evaluates the forward normal operator :math:`A^H A` for non-Cartesian
MRI with low-rank (subspace) modeling, using a Toeplitz
embedding so that no non-uniform FFT is needed inside the iteration loop.

Array layout
------------
The C library, and the project documentation, describe every array in
**column-major** (MATLAB) order. NumPy and CuPy are row-major, so *the
dimension order is reversed here*, which leaves the underlying memory layout
identical and therefore requires no data movement:

============================  =======================================
column-major (docs, MATLAB)   row-major (this module, CuPy)
============================  =======================================
``x[Nx, Ny, Nz, L]``          ``x[L, Nz, Ny, Nx]``
``SEs[Nx, Ny, Nz, Nc]``       ``SEs[Nc, Nz, Ny, Nx]``
``phi2_toep[Mx, My, Mz, T]``  ``phi2_toep[T, Mz, My, Mx]``
``phi2[Ntrajs, L, L]``        ``phi2[L, L, Ntrajs]``
``phi2[Ntrajs, Nkz, L, L]``   ``phi2[L, L, Nkz, Ntrajs]`` (stack)
``traj[Ntrajs, Nkx, ndim]``   ``traj[ndim, Nkx, Ntrajs]``
============================  =======================================

Every array must be a C-contiguous CuPy array resident on the GPU; ``complex64``
for the data arrays, ``float32`` for ``traj`` and ``int64`` for ``mask``.
Masks use **0-based** linear indices into the centered upsampled grid.

Devices
-------
A call runs on ``cfg.gpu_device_id``, or on CuPy's current device when that
is -1 (the default); an :class:`AhAOp` runs on the device it was created on
(its primary device). Every array argument must live on that device:
an array on another GPU raises :class:`ValueError` naming both devices.
Outputs the functions allocate are created on that device too, whichever
device is current.

Gram blocks
-----------
The temporal basis :math:`\\Phi` is **rank x time** (MATLAB ``Phi_rt``,
``[L, T]``) and the spatial coefficients keep the rank as their last
column-major dimension. The Gram block of a readout (and kz encode) is

.. math::

    \\Phi_2 = \\sum_{t \\in \\mathcal{T}} \\Phi(:,t)\\,\\Phi(:,t)^H ,

MATLAB ``Phi_rt(:, idx) * Phi_rt(:, idx)'``, and every block-diagonal
multiplication treats the rank vector :math:`v` of a k-space location as a
**row vector multiplied from the right**, :math:`v \\leftarrow v\\,\\Phi_2`
(MATLAB ``reshape(k, [], L) * Phi2``). The same holds for the
Toeplitz blocks in ``phi2_toep``. In NumPy terms, with a row-major
``phi2[a, b, ...]`` holding column-major entry ``(b, a)``::

    out[l] = sum_m v[m] * Phi2[m, l] = sum_m phi2[l, m] * v[m]

Gram blocks stored ``[L, L, Ntrajs, Nz]`` and read with h5py (row-major
``(Nz, Ntrajs, L, L)``) is passed as ``P.transpose(2, 3, 0, 1)`` (plus a kz
fftshift if their kz order is natural).

Backends
--------
Which array library is used is decided at run time by
:func:`mr_aha.backend`: on **CUDA** every array is a CuPy device array and
the library receives device pointers; on **Metal** every array is a NumPy
array and the library receives host addresses in unified memory. The
private helpers :func:`_xp` and :func:`_ptr` implement that switch (and
:func:`_device` / :func:`_on` the device rules above); all public functions
go through them.

Calling pattern
---------------
Every public function follows the same structure: validate sizes against
the configuration (in Python, so that errors name the argument and mention
the reversed shapes), allocate the output with the backend's array module
on the call's device when none is given, convert each array to a raw pointer
with :func:`_ptr` (which also checks type, dtype, contiguity and device), call
the C entry point, and turn a non-zero status into :class:`MRError` with
:func:`mr_aha._lib.check`.
No array data is ever copied or transposed by this module.
"""

from __future__ import annotations

import contextlib
import ctypes
import numbers
from typing import Optional, Sequence

# Everything that touches the C ABI comes from the ctypes binding.
from ._lib import (
    DEFAULT_MASK_RADIUS,
    OP_ALL_DEVICES,
    OP_SHARE_PRIMARY,
    OP_TOEP_SOURCES,
    MRConfig,
    MRError,
    MROpInfo,
    MROpInputs,
    MROpOptions,
    OpMethod,
    ToepDist,
    TrajType,
    Triangulation,
    backend,
    check,
    lib,
)

# Public names of this module (re-exported by mr_aha/__init__.py).
__all__ = [
    "DEFAULT_MASK_RADIUS",
    "MRConfig",
    "MRError",
    "TrajType",
    "Triangulation",
    "make_config",
    "num_tri",
    "phi2_toep_shape",
    "calc_mask",
    "calc_toep",
    "aha_toeplitz",
    "AhAOp",
    "create_op",
]


def _cupy():
    """Import CuPy lazily so that ``import mr_aha`` works without a GPU.

    Returns:
        The imported :mod:`cupy` module.

    Raises:
        ImportError: If CuPy is not installed.
    """
    # Imported on first use only: the Metal backend and CPU-only tooling
    # (docs, config building) must work without CuPy installed.
    try:
        import cupy  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "mr_aha's Python interface needs CuPy for GPU array management; "
            "install the wheel matching your CUDA toolkit, e.g. "
            "`pip install cupy-cuda12x`."
        ) from exc
    return cupy


def _xp():
    """Array module matching the loaded backend.

    Returns:
        :mod:`cupy` for the CUDA backend (arrays live in GPU memory) or
        :mod:`numpy` for the Metal backend (Apple silicon: arrays are ordinary
        host arrays in unified memory, which the GPU reads in place).

    Raises:
        ImportError: On the CUDA backend when CuPy is not installed.
    """
    if backend() == "cuda":
        return _cupy()
    import numpy  # noqa: PLC0415
    return numpy


def _device(cfg) -> Optional[int]:
    """The CUDA device a call with ``cfg`` runs on.

    Args:
        cfg: Configuration; its ``gpu_device_id``, or the current CuPy device
            when that is -1.

    Returns:
        The CUDA ordinal, or ``None`` on the Metal backend (one GPU, nothing
        to check).
    """
    if backend() != "cuda":
        return None
    if cfg.gpu_device_id >= 0:
        return int(cfg.gpu_device_id)
    return int(_cupy().cuda.runtime.getDevice())


def _on(device: Optional[int]):
    """Context manager that makes ``device`` current while outputs are
    allocated, so they live where the library writes them.

    Args:
        device: CUDA ordinal from :func:`_device`, or ``None`` (Metal).

    Returns:
        ``cupy.cuda.Device(device)``, or a no-op context for ``None``.
    """
    if device is None:
        return contextlib.nullcontext()
    return _cupy().cuda.Device(device)


def _ptr(array, name: str, dtype, allow_none: bool = False,
         device: Optional[int] = None):
    """Validate an array and return the raw pointer the C API expects.

    For the CUDA backend the array must be a CuPy array and the pointer is a
    device pointer; for the Metal backend it must be a NumPy array and the
    pointer is its host address (unified memory).

    Args:
        array: The array, or ``None`` when ``allow_none``.
        name: Argument name, used in error messages.
        dtype: Required dtype, as a NumPy dtype specifier.
        allow_none: Whether ``None`` is acceptable.
        device: CUDA ordinal the call runs on (from :func:`_device`); a CuPy
            array on another device is rejected. ``None`` skips the check.

    Returns:
        The pointer as an ``int``, or ``None``.

    Raises:
        TypeError: If the array is not of the backend's array type or does not
            have the required dtype.
        ValueError: If the array is not C-contiguous, or lives on another
            device than ``device``.

    Note:
        Only type, dtype, contiguity and device are checked here; the element
        count is checked by the callers (:func:`_check_size`). The library
        checks the device again, so a call never launches on arrays of
        another GPU (which used to abort the process).
    """
    # --- NULL handling: optional arguments (mask, ...) map to a C NULL. ---
    if array is None:
        if allow_none:
            return None
        raise TypeError(f"{name} must not be None")
    # --- Array type must match the backend (CuPy on CUDA, NumPy on Metal);
    #     a host array on CUDA would otherwise pass a host address as a
    #     device pointer. ---
    xp = _xp()
    if not isinstance(array, xp.ndarray):
        raise TypeError(
            f"{name} must be a {xp.__name__}.ndarray for the {backend()} "
            f"backend, got {type(array).__name__}"
        )
    # --- Exact dtype: the C side reinterprets the memory, so no implicit
    #     casting is possible (complex64 == mr_complex, float32, int64). ---
    if array.dtype != xp.dtype(dtype):
        raise TypeError(f"{name} must have dtype {xp.dtype(dtype)}, got {array.dtype}")
    # --- C-contiguity: the library indexes the buffer densely; a strided
    #     view would be read as if it were packed. ---
    if not array.flags.c_contiguous:
        raise ValueError(
            f"{name} must be C-contiguous; call {xp.__name__}.ascontiguousarray first"
        )
    # --- Raw address: host address for NumPy, device pointer for CuPy. ---
    if xp.__name__ == "numpy":
        return array.ctypes.data
    # --- Device: a kernel on `device` cannot read another GPU's memory. ---
    if device is not None and array.device.id != device:
        raise ValueError(
            f"{name} is on CUDA device {array.device.id}, but this call runs on "
            f"device {device}; create it inside `with cupy.cuda.Device({device}):` "
            f"or run the call on device {array.device.id}"
        )
    return array.data.ptr

def make_config(
    traj_type,
    n_dim: Sequence[int],
    L: int,
    *,
    phi2_dim: Optional[Sequence[int]] = None,
    triangulation="lower",
    is_masked: bool = False,
    num_masked: int = 0,
    n_coils: int = 1,
    eps: float = 1e-6,
    gpu_device_id: int = -1,
    stream=None,
    mem_fraction: float = 0.5,
    verbose: bool = False,
    mask_radius: int = DEFAULT_MASK_RADIUS,
) -> MRConfig:
    """Build a validated :class:`MRConfig`.

    Args:
        traj_type: ``'2D'``, ``'3D'`` or ``'stack'`` (or a :class:`TrajType`).
        n_dim: Image matrix size, ``(Nx, Ny)`` or ``(Nx, Ny, Nz)``, given in
            **column-major order** just as in the documentation.
        L: Number of ranks.
        phi2_dim: Upsampled Toeplitz size ``(Mx, My[, Mz])``. Defaults to
            ``2 * n_dim``, except along kz of a stack trajectory where
            ``Mz = Nz`` because that direction is already Cartesian.
        triangulation: ``'lower'`` (default) or ``'upper'``.
        is_masked: Whether ``phi2_toep`` is stored only at masked locations.
        num_masked: Number of masked locations; inferred from the mask by
            :func:`calc_toep` when left at 0.
        n_coils: Number of receive coils. ``SEs`` holds one map per coil,
            shared by every rank.
        eps: cufinufft tolerance used by :func:`calc_toep`.
        gpu_device_id: CUDA device, or ``-1`` (default) to use whichever device
            is current, which is what CuPy callers want. Every array passed
            with this configuration must live on that device.
        stream: A :class:`cupy.cuda.Stream`, a raw stream handle, or ``None``.
        mem_fraction: Share of the free device memory :func:`calc_toep` may use.
        verbose: Print per-stage progress.
        mask_radius: Neighborhood radius of :func:`calc_mask` in upsampled
            grid cells (>= 0): the locations within this many cells of a
            sample are kept.

    Returns:
        A populated and validated :class:`MRConfig`.

    Raises:
        ValueError: If ``n_dim`` or ``phi2_dim`` has the wrong length, or a
            string argument (``traj_type``, ``triangulation``) is unknown.
        TypeError: If ``stream`` is not ``None``, an int or an object with
            ``.ptr``.
        MRError: If the library rejects the configuration.

    Note:
        ``is_masked=True`` with ``num_masked=0`` is accepted here (the mask
        usually does not exist yet); the count is filled in later by
        :func:`calc_toep` / :func:`create_op` from the mask's size.
    """
    # --- Library defaults for this trajectory family (also sets
    #     n_spatial: 2 for '2D', 3 otherwise, and every size to 1). ---
    tt = TrajType.parse(traj_type)
    cfg = MRConfig()
    check(lib.mr_config_defaults(ctypes.byref(cfg), tt), "mr_config_defaults")

    # --- Image size: exactly n_spatial entries, column-major order. ---
    n_spatial = cfg.n_spatial
    n_dim = [int(v) for v in n_dim]
    if len(n_dim) != n_spatial:
        raise ValueError(
            f"n_dim must have {n_spatial} entries for this trajectory type, "
            f"got {len(n_dim)}"
        )

    # --- Upsampled Toeplitz grid: 2x oversampling by default, except the
    #     already-Cartesian kz axis of a stack, which is not upsampled. ---
    if phi2_dim is None:
        phi2_dim = [2 * v for v in n_dim]
        if tt == TrajType.STACK:
            phi2_dim[2] = n_dim[2]
    else:
        phi2_dim = [int(v) for v in phi2_dim]
    if len(phi2_dim) != n_spatial:
        raise ValueError(
            f"phi2_dim must have {n_spatial} entries, got {len(phi2_dim)}"
        )

    # --- Copy the sizes in; entries beyond n_spatial stay 1 (defaults). ---
    for i in range(n_spatial):
        cfg.n_dim[i] = n_dim[i]
        cfg.phi2_dim[i] = phi2_dim[i]

    # --- Scalar fields, coerced to the C types of the struct (bools to 0/1,
    #     strings to enum values, the stream object to a raw handle). ---
    cfg.L = int(L)
    cfg.triangulation = Triangulation.parse(triangulation)
    cfg.is_masked = 1 if is_masked else 0
    cfg.num_masked = int(num_masked)
    cfg.n_coils = int(n_coils)
    cfg.eps = float(eps)
    cfg.gpu_device_id = int(gpu_device_id)
    cfg.mem_fraction = float(mem_fraction)
    cfg.verbose = 1 if verbose else 0
    cfg.mask_radius = int(mask_radius)
    cfg.stream = _stream_ptr(stream)

    # A masked configuration may be created before its mask exists (e.g. to
    # call calc_mask); num_masked is then filled in by calc_toep.
    # Validation runs on a throw-away copy so that the returned cfg keeps
    # is_masked set.
    probe = MRConfig.from_buffer_copy(cfg)
    if probe.is_masked and probe.num_masked == 0:
        probe.is_masked = 0
    check(lib.mr_config_validate(ctypes.byref(probe)), "mr_config_validate")
    return cfg


def _stream_ptr(stream):
    """Extract a raw ``cudaStream_t`` from whatever the caller passed.

    Args:
        stream: ``None``, an ``int`` handle, or an object exposing ``.ptr``
            (as :class:`cupy.cuda.Stream` does).

    Returns:
        The stream handle as an ``int``, or ``None`` for the default stream.
        A zero handle (CuPy's null stream) is also mapped to ``None``.

    Raises:
        TypeError: If ``stream`` is none of the above.
    """
    # No stream: the library uses the CUDA default stream (NULL).
    if stream is None:
        return None
    # Raw handle given as an integer address.
    if isinstance(stream, int):
        return stream or None
    # Stream objects (cupy.cuda.Stream, ExternalStream, ...) expose .ptr.
    ptr = getattr(stream, "ptr", None)
    if ptr is None:
        raise TypeError("stream must be None, an int handle, or expose a .ptr")
    return int(ptr) or None


def num_tri(L: int) -> int:
    """Number of stored entries of one packed Hermitian block.

    Args:
        L: Rank.

    Returns:
        ``L * (L + 1) // 2`` (0 when ``L <= 0``), computed by the library's
        ``mr_num_tri``.
    """
    return int(lib.mr_num_tri(int(L)))


def phi2_toep_shape(cfg: MRConfig) -> tuple:
    """Row-major shape of the ``phi2_toep`` array for a configuration.

    Args:
        cfg: A configuration from :func:`make_config`.

    Returns:
        ``(ntri, num_masked)`` when masked, else ``(ntri, Mz, My, Mx)`` for a
        3D/stack operator or ``(ntri, My, Mx)`` for a 2D one -- i.e. the
        column-major shapes of the documentation, reversed.

    Note:
        For a masked configuration ``cfg.num_masked`` must already be set
        (it is 0 straight after :func:`make_config`).
    """
    # Leading axis: one packed triangular component per row-major slab.
    ntri = num_tri(cfg.L)
    # Masked: one value per retained grid location.
    if cfg.is_masked:
        return (ntri, int(cfg.num_masked))
    # Unmasked: the full upsampled grid, spatial axes reversed for row-major.
    dims = [cfg.phi2_dim[i] for i in range(cfg.n_spatial)]
    return tuple([ntri] + list(reversed(dims)))


def _check_size(array, expected: int, name: str) -> None:
    """Verify an array's element count.

    Only the total size is compared, not the shape: any shape with the right
    number of elements is accepted, because the C API sees a flat buffer.

    Args:
        array: The CuPy array to check.
        expected: Expected number of elements.
        name: Argument name, used in the error message.

    Raises:
        ValueError: If the sizes disagree.
    """
    if array.size != expected:
        raise ValueError(
            f"{name} has {array.size} elements but {expected} were expected "
            f"(remember that Python shapes are the reverse of the "
            f"column-major shapes in the documentation)"
        )


def _check_traj(cfg: MRConfig, traj):
    """Validate a trajectory array and return ``(Ntrajs, Nkx)``.

    Args:
        cfg: Configuration that fixes the number of coordinates.
        traj: ``float32`` CuPy array shaped ``(ndim, Nkx, Ntrajs)``.

    Returns:
        Tuple ``(Ntrajs, Nkx)``.

    Raises:
        ValueError: If ``traj`` is not shaped ``(ndim, Nkx, Ntrajs)``.
    """
    # Coordinates per sample: (kx, ky, kz) only for a fully 3D trajectory;
    # 2D and stack trajectories carry (kx, ky) (kz of a stack is Cartesian).
    ndim_traj = 3 if cfg.traj_type == TrajType.THREE_D else 2
    if traj.ndim != 3 or traj.shape[0] != ndim_traj:
        raise ValueError(
            f"traj must be shaped (ndim, Nkx, Ntrajs) with ndim = {ndim_traj}, "
            f"got {traj.shape}"
        )
    # Unlike the other arrays, the shape (not just the size) is checked,
    # because Ntrajs and Nkx are read from it.
    _, Nkx, Ntrajs = traj.shape
    return int(Ntrajs), int(Nkx)


def calc_mask(cfg: MRConfig, traj, *, radius: Optional[int] = None):
    """Derive the masked-operator sample set from the trajectory alone.

    Every sample is mapped to its nearest point on the upsampled grid
    (``rint(k * M / (2 pi)) + M // 2`` per axis, periodic) and every location
    within ``radius`` cells of such a point (Chebyshev distance, i.e. a
    ``(2r+1)^d`` box) is kept. No NUFFT is needed. The default radius 2
    matches the unmasked accuracy on densely sampled radial and 3D
    trajectories while keeping roughly the sampled disk or ball; sparse
    trajectories need a larger radius.

    For a stack trajectory the in-plane mask is repeated over all kz planes.
    https://mikecjz.github.io/MR_AHA_docs/benchmarks/neighbor-mask.html
    has the measurements.

    Typical use::

        cfg  = mr_aha.make_config('3D', (160,) * 3, L=12, n_coils=12,
                                  is_masked=True)
        mask = mr_aha.calc_mask(cfg, traj)
        with mr_aha.create_op(cfg, SEs, phi2, traj, mask) as op:  # sets num_masked
            y = op(x)

    Args:
        cfg: Configuration from :func:`make_config`. Not modified.
        traj: ``float32`` trajectory shaped ``(ndim, Nkx, Ntrajs)`` (CuPy on
            CUDA, NumPy on Metal).
        radius: Neighborhood radius in upsampled grid cells (>= 0), keyword
            only. Defaults to ``cfg.mask_radius``.

    Returns:
        An ``int64`` array (CuPy on CUDA, NumPy on Metal) of sorted, 0-based
        linear indices into the centered upsampled grid ``[Mx, My, Mz]``
        (column-major).

    Raises:
        ValueError: If ``traj`` is malformed or on another GPU than the one
            the call runs on.
        MRError: If the library reports a failure.
    """
    # --- Validate the trajectory and override the radius on a private copy
    #     of the configuration. ---
    xp = _xp()
    Ntrajs, Nkx = _check_traj(cfg, traj)
    c = MRConfig.from_buffer_copy(cfg)  # private copy; the caller's is untouched
    if radius is not None:
        c.mask_radius = int(radius)

    # --- Worst-case output buffer on the device the call runs on: every
    #     upsampled grid point kept (mr_pad_size entries), plus a host int64
    #     for the actual count. ---
    dev = _device(c)
    p_traj = _ptr(traj, "traj", "float32", device=dev)
    with _on(dev):
        buf = xp.empty(int(lib.mr_pad_size(ctypes.byref(c))), dtype=xp.int64)
        n = ctypes.c_int64(0)
        check(
            lib.mr_calc_mask(
                ctypes.byref(c),
                p_traj,
                ctypes.c_int64(Ntrajs),
                ctypes.c_int64(Nkx),
                _ptr(buf, "mask", "int64"),
                ctypes.byref(n),
            ),
            "mr_calc_mask",
        )
        # --- Shrink to the retained count. ---
        mask = buf[: n.value].copy()  # shrink to fit and release the worst case
    del buf
    return mask


def _check_gram(cfg: MRConfig, phi2, traj, mask):
    """Validate the inputs of :func:`calc_toep` and complete ``cfg``.

    Checks the sizes of ``phi2`` and ``traj`` against ``cfg`` and, in masked
    mode, that a mask is given; fills in ``cfg.num_masked`` from the mask when
    it is still 0.

    Args:
        cfg: Configuration; ``num_masked`` may be updated.
        phi2: Gram blocks, see :func:`calc_toep`.
        traj: Trajectory, see :func:`calc_toep`.
        mask: Mask or ``None``.

    Returns:
        ``(Ntrajs, Nkx)``.

    Raises:
        ValueError: If an array has the wrong size or a mask is missing.
        MRError: If the completed configuration fails ``mr_config_validate``
            (e.g. the mask is larger than the upsampled grid).

    Note:
        This mutates the caller's ``cfg`` (``num_masked``) on purpose, so that
        the same configuration can then be used with :func:`aha_toeplitz`
        and :func:`phi2_toep_shape`.
    """
    # --- Trajectory shape and Gram-block size: L*L blocks per readout (and
    #     per kz encode of a stack, Nkz == Mz). ---
    Ntrajs, Nkx = _check_traj(cfg, traj)
    nkz = cfg.phi2_dim[2] if cfg.traj_type == TrajType.STACK else 1
    _check_size(phi2, cfg.L * cfg.L * nkz * Ntrajs, "phi2")
    # --- Masked mode: a mask is mandatory; num_masked is either completed
    #     from it (and the now-complete cfg re-validated) or must agree. ---
    if cfg.is_masked:
        if mask is None:
            raise ValueError("cfg.is_masked is set, so a mask is required")
        if cfg.num_masked == 0:
            cfg.num_masked = int(mask.size)
            check(lib.mr_config_validate(ctypes.byref(cfg)), "mr_config_validate")
        elif int(mask.size) != int(cfg.num_masked):
            raise ValueError(
                f"mask has {mask.size} elements but cfg.num_masked is "
                f"{cfg.num_masked}"
            )
    return Ntrajs, Nkx


def calc_toep(cfg: MRConfig, phi2, traj, mask=None, out=None,
              nufft: Optional[str] = None):
    """Pre-compute the block-diagonal Toeplitz operator ``phi2_toep``.

    Args:
        cfg: Configuration from :func:`make_config`. ``cfg.phi2_dim`` selects
            the upsampled grid the kernel is evaluated on.
        phi2: ``complex64`` CuPy array of Gram blocks
            :math:`\\Phi_2 = \\Phi\\Phi^H` (rank x time :math:`\\Phi`, see
            the module docstring), shaped ``(L, L, Ntrajs)`` for
            ``'2D'``/``'3D'`` or ``(L, L, Nkz, Ntrajs)`` for ``'stack'`` (the
            column-major ``[Ntrajs, L, L]`` / ``[Ntrajs, Nkz, L, L]`` of the
            documentation, reversed). Element ``phi2[j, i, ...]`` is entry
            ``(i, j)`` of the block (the column-major layout of the C API).
        traj: ``float32`` CuPy array of non-Cartesian coordinates shaped
            ``(ndim, Nkx, Ntrajs)``, in radians per unit of the un-padded image
            grid (the usual ``[-pi, pi)`` range). ``ndim`` is 2 for ``'2D'``
            and ``'stack'``, 3 for ``'3D'``.
        mask: ``int64`` CuPy array of 0-based linear indices into the centered
            upsampled grid, typically from :func:`calc_mask`. Required when
            ``cfg.is_masked``.
        out: Optional pre-allocated ``complex64`` output of the right size.
            Allocated on the device the call runs on when not given.
        nufft: Where the type-1 NUFFT runs. ``None`` (default) picks
            ``'library'`` on the CUDA backend (cufinufft inside the C library,
            one call) and ``'mlx'`` on the Metal backend (mlx-nufft in Python,
            then the C library finishes; see :mod:`mr_aha._psf`).
            ``'finufft'`` uses CPU FINUFFT for the same two-stage path, for
            validation.

    Returns:
        The ``complex64`` array ``phi2_toep`` (CuPy on CUDA, NumPy on Metal),
        shaped as described by :func:`phi2_toep_shape`.

    Raises:
        ValueError: If an array has the wrong size, is on another GPU than
            the one the call runs on, or a mask is missing, or ``nufft``
            names an unknown engine.
        ImportError: If the selected NUFFT engine is not installed.
        MRError: If the library reports a failure.

    Note:
        In masked mode ``cfg.num_masked`` is filled in from ``mask`` when it
        is 0 (the caller's ``cfg`` is modified).
    """
    # --- Validate inputs (completes cfg.num_masked when masked). ---
    xp = _xp()
    Ntrajs, Nkx = _check_gram(cfg, phi2, traj, mask)

    # --- Output: allocate with the row-major kernel shape, or check the
    #     caller's buffer by size (its dtype/contiguity are checked by
    #     _ptr below). ---
    shape = phi2_toep_shape(cfg)
    expected = int(lib.mr_phi2_toep_size(ctypes.byref(cfg)))
    dev = _device(cfg)
    if out is None:
        with _on(dev):
            out = xp.empty(shape, dtype=xp.complex64)
    else:
        _check_size(out, expected, "out")

    # --- Choose where the type-1 NUFFT runs: inside the library (CUDA
    #     default) or in Python via mr_aha._psf (Metal default, or forced). ---
    if nufft is None:
        nufft = "library" if backend() == "cuda" else "mlx"
    if nufft != "library":
        # Validate the arrays up front, then run the two stages on the
        # device the library uses.
        _ptr(phi2, "phi2", "complex64", device=dev)
        _ptr(traj, "traj", "float32", device=dev)
        _ptr(mask, "mask", "int64", allow_none=True, device=dev)
        _ptr(out, "out", "complex64", device=dev)
        from ._psf import calc_toep_two_stage  # noqa: PLC0415
        with _on(dev):
            calc_toep_two_stage(cfg, phi2, traj, mask, out, nufft, xp, _ptr)
        return out

    # --- One-shot library path: mr_calc_toep does the NUFFT, inverse FFT,
    #     scaling and mask gather on the GPU, writing straight into `out`. ---
    check(
        lib.mr_calc_toep(
            ctypes.byref(cfg),
            _ptr(phi2, "phi2", "complex64", device=dev),
            _ptr(traj, "traj", "float32", device=dev),
            ctypes.c_int64(int(Ntrajs)),
            ctypes.c_int64(int(Nkx)),
            _ptr(mask, "mask", "int64", allow_none=True, device=dev),
            _ptr(out, "out", "complex64", device=dev),
        ),
        "mr_calc_toep",
    )
    return out


def aha_toeplitz(cfg: MRConfig, x, SEs, phi2_toep, mask=None, out=None):
    """One-shot, stateless Toeplitz :math:`A^H A` (``mr_aha_toeplitz``).

    The low-level primitive: applies a finished kernel once, on
    ``cfg.gpu_device_id`` (or the current device), creating and destroying the working buffers on every call. Use
    :func:`create_op` for anything applied more than once (it builds the
    kernel from the Gram blocks, keeps every buffer and can be multi-GPU).

    Args:
        cfg: Configuration from :func:`make_config`.
        x: ``complex64`` array shaped ``(L, Ny, Nx)`` (2D) or
            ``(L, Nz, Ny, Nx)`` (3D/stack).
        SEs: ``complex64`` sensitivity maps shaped ``(Ncoils, Nz, Ny, Nx)``,
            or ``(Ncoils, Ny, Nx)`` in 2D. One map per coil, shared by every
            rank.
        phi2_toep: ``complex64`` kernel from :func:`calc_toep`.
        mask: ``int64`` 0-based linear indices; required when
            ``cfg.is_masked``.
        out: Optional pre-allocated ``complex64`` output shaped like ``x``.

    Returns:
        The ``complex64`` array ``AhAx`` (CuPy on CUDA, NumPy on Metal),
        shaped like ``x``.

    Raises:
        ValueError: If an array has the wrong size, is on another GPU than
            the one the call runs on, or a mask is missing.
        MRError: If the library reports a failure.

    Note:
        Unlike :func:`calc_toep`, this function does not fill in
        ``cfg.num_masked`` from ``mask`` and does not compare the two; pass
        the configuration :func:`calc_toep` completed.
    """
    # --- Size checks against the library's own size helpers. ---
    xp = _xp()
    _check_size(x, int(lib.mr_x_size(ctypes.byref(cfg))), "x")
    _check_size(SEs, int(lib.mr_se_size(ctypes.byref(cfg))), "SEs")
    _check_size(phi2_toep, int(lib.mr_phi2_toep_size(ctypes.byref(cfg))),
                "phi2_toep")
    if cfg.is_masked and mask is None:
        raise ValueError("cfg.is_masked is set, so a mask is required")
    # --- Output buffer on the device the call runs on (fully overwritten
    #     by the library, so np/cp.empty is enough). ---
    dev = _device(cfg)
    if out is None:
        with _on(dev):
            out = xp.empty(x.shape, dtype=xp.complex64)
    else:
        _check_size(out, x.size, "out")
    # --- One call: plan create + execute + destroy inside the library. ---
    check(
        lib.mr_aha_toeplitz(
            ctypes.byref(cfg),
            _ptr(x, "x", "complex64", device=dev),
            _ptr(SEs, "SEs", "complex64", device=dev),
            _ptr(phi2_toep, "phi2_toep", "complex64", device=dev),
            _ptr(mask, "mask", "int64", allow_none=True, device=dev),
            _ptr(out, "out", "complex64", device=dev),
        ),
        "mr_aha_toeplitz",
    )
    return out


def _devices_arg(devices):
    """Convert the ``devices`` argument of :func:`create_op` for the C API.

    Args:
        devices: ``None`` (the current device only), ``'all'`` (every visible
            device), an ``int`` ordinal or a sequence of ordinals.

    Returns:
        ``(ctypes int array or None, n_devices)`` for ``mr_op_options``.

    Raises:
        ValueError: If ``devices`` is a string other than ``'all'``.

    Note:
        The returned ``ctypes`` array must be kept referenced until
        ``mr_op_create`` returns, because ``mr_op_options.devices`` only
        stores its address.
    """
    # None: primary (current) device only.
    if devices is None:
        return None, 0
    # 'all': NULL list with the MR_OP_ALL_DEVICES sentinel count.
    if isinstance(devices, str):
        if devices.lower() != "all":
            raise ValueError(f"devices must be None, 'all', an int or a list; "
                             f"got {devices!r}")
        return None, OP_ALL_DEVICES
    # A single ordinal, or any iterable of ordinals, becomes a C int array.
    # Duplicates and the primary are left in: the library ignores them.
    if isinstance(devices, numbers.Integral):  # also NumPy integer scalars
        devices = [devices]
    devices = [int(d) for d in devices]
    if not devices:
        return None, 0
    return (ctypes.c_int * len(devices))(*devices), len(devices)


#: Options accepted in ``nufft_opts`` of :func:`create_op`.
_NUFFT_OPTS = ("upsampfac", "gpu_method")


class AhAOp:
    """The :math:`A^H A` operator: one object, built from the Gram blocks.

    Create it with :meth:`create_op` (or the module-level :func:`create_op`),
    then call :meth:`apply` (or the object itself) as often as needed:

    >>> with mr_aha.create_op(cfg, SEs, phi2, traj) as op:   # doctest: +SKIP
    ...     y = op(x)

    The operator holds everything it needs: the sensitivity maps and either
    the Toeplitz kernel (``method='toeplitz'``, computed at creation) or the
    NUFFT plans and Gram blocks (``method='nufft'``). Whether it is single- or
    multi-GPU is decided at creation (``devices``); multi-GPU, the
    coils are split over the GPUs and the partial results summed on the
    current (primary) device. Inputs and outputs live on the primary device.

    Use it as a context manager, or call :meth:`close`, to release the GPU
    memory promptly.

    Internal state (set by :meth:`create_op`):

    * ``_handle`` -- ``ctypes.c_void_p`` holding the C ``mr_op``; NULL once
      closed, and always NULL for a Metal NUFFT operator.
    * ``_impl`` -- the :class:`mr_aha.nufft._MlxNufft` delegate of a Metal
      NUFFT operator, else ``None``.
    * ``_keep`` -- tuple of arrays the operator must keep alive (arrays the
      library uses in place, or the inputs the Metal delegate needs per
      application).
    * ``_cfg`` -- the operator's private copy of the configuration.
    * ``_method`` -- ``'toeplitz'`` or ``'nufft'``.
    * ``_info`` / ``_toep_ms`` -- Metal only: the synthesized :attr:`info`
      dict of a NUFFT operator, and the Python-measured kernel time.
    """

    def __init__(self, *args, **kwargs):
        """Direct construction is forbidden; use :func:`create_op`.

        Raises:
            TypeError: Always.
        """
        raise TypeError(
            "AhAOp is created with mr_aha.create_op(cfg, SEs, phi2, traj, ...) "
            "(or AhAOp.create_op), not by calling the class"
        )

    @classmethod
    def create_op(cls, cfg: MRConfig, SEs, phi2, traj, mask=None, *,
                  method: str = "toeplitz", devices=None,
                  toep_dist: str = "auto", share_primary: bool = True,
                  nufft_opts: Optional[dict] = None,
                  _phi2_toep=None) -> "AhAOp":
        """Create the :math:`A^H A` operator (``mr_op_create``).

        Args:
            cfg: Configuration from :func:`make_config`. ``n_coils`` maps are
                used; ``cfg.stream`` is the stream :meth:`apply` is ordered
                on. ``cfg.num_masked`` is filled in from ``mask`` when 0.
            SEs: ``complex64`` sensitivity maps ``(Ncoils, Nz, Ny, Nx)``, or
                ``(Ncoils, Ny, Nx)`` in 2D; one map per coil, shared by every
                rank.
            phi2: ``complex64`` Gram blocks :math:`\\Phi_2 = \\Phi\\Phi^H`
                (rank x time :math:`\\Phi`), ``(L, L, Ntrajs)`` or, for a
                stack, ``(L, L, Nkz, Ntrajs)``; see :func:`calc_toep`.
            traj: ``float32`` trajectory ``(ndim, Nkx, Ntrajs)`` in radians;
                see :func:`calc_toep`.
            mask: ``int64`` mask from :func:`calc_mask`; required when
                ``cfg.is_masked`` (Toeplitz method only).
            method: ``'toeplitz'`` (default): the kernel ``phi2_toep`` is
                computed here and every application is FFT + block-diagonal
                multiplication. ``'nufft'``: every application runs, per coil,
                a type-2 NUFFT, the Gram multiplication on the samples and a
                type-1 NUFFT (cufinufft); no kernel, so far less memory but
                more time per application. Both evaluate the same operator
                (to within the NUFFT tolerance ``cfg.eps``). ``'nufft'``
                rejects masked configurations.
            devices: ``None`` (default): the current device only. ``'all'``:
                every visible GPU. An ``int`` or a list of CUDA ordinals: those
                GPUs (the current device always takes part). The library may
                use fewer: with ``C`` coils on ``G`` GPUs, the smallest number
                with the same ``ceil(C/G)`` coils per GPU, and one GPU for
                problems too small to gain; :attr:`info` reports the choice.
                On Metal only ``None``, ``0``, ``[0]`` and ``'all'`` (the one
                GPU) are accepted.
            toep_dist: multi-GPU Toeplitz: how every GPU gets its copy
                of the kernel. ``'auto'`` (default) chooses between
                ``'split'`` (every GPU computes a share, the shares are
                exchanged) and ``'replicate'`` (every GPU computes the whole
                kernel, no transfers) with a cost model; ``'broadcast'``: the
                primary computes it and copies it to the others. The
                environment variable ``MR_AHA_TOEP_SPLIT`` overrides it.
            share_primary: Use ``SEs`` and ``mask`` in place on the primary
                device instead of copying them (default; saves a copy of the
                maps). The operator then keeps references to these arrays,
                which must not be modified in place while it is open.
            nufft_opts: ``method='nufft'`` only: ``{'upsampfac': 2.0,
                'gpu_method': 0}`` (cufinufft's upsampling factor, default 2,
                and cufinufft's ``gpu_method`` for both transforms, 1 or 2;
                0, the default, uses method 1 for the type-1 transform and
                cufinufft's choice for the type-2 one).
            _phi2_toep: Private: a finished kernel to use instead of
                computing one (tests, benchmarks, and the Metal backend
                internally). ``phi2`` and ``traj`` may then be ``None``.

        Returns:
            The operator.

        Raises:
            ValueError: On inconsistent arguments (sizes, method, devices,
                masked NUFFT), or an array on another GPU than the primary.
            MRError: If the library reports a failure.
            ImportError: On Metal, if MLX / mlx-nufft is missing.
        """
        # --- Bypass __init__ (which forbids direct construction) and set the
        #     attributes close()/__del__ rely on first, so that a failure
        #     part-way leaves an object that can be finalized safely. ---
        self = cls.__new__(cls)
        self._handle = ctypes.c_void_p()
        self._keep = ()
        self._impl = None
        # Primary device: every input and output lives there (None on Metal).
        self._device = _device(cfg)
        # --- Method: normalize to its canonical string. ---
        self._method = OpMethod._TO_STR[OpMethod.parse(method)]
        is_nufft = self._method == "nufft"
        if is_nufft and cfg.is_masked:
            raise ValueError("method='nufft' has no kernel to mask; build the "
                             "configuration with is_masked=False")
        # --- nufft_opts: only meaningful for method='nufft', and only the
        #     keys mr_op_options can carry. ---
        nufft_opts = dict(nufft_opts or {})
        if not is_nufft and nufft_opts:
            raise ValueError("nufft_opts is only used with method='nufft'")
        unknown = set(nufft_opts) - set(_NUFFT_OPTS)
        if unknown:
            raise ValueError(f"unknown nufft_opts {sorted(unknown)}; accepted: "
                             f"{list(_NUFFT_OPTS)}")
        # --- Input validation. SEs is always required. Then either the
        #     private injected-kernel case (no Gram blocks/trajectory needed)
        #     or the normal case, validated like calc_toep. Both complete
        #     cfg.num_masked from the mask (mutating the caller's cfg). ---
        _check_size(SEs, int(lib.mr_se_size(ctypes.byref(cfg))), "SEs")
        if _phi2_toep is not None and phi2 is None and traj is None and not is_nufft:
            # Injected kernel: the Gram blocks are not needed.
            Ntrajs, Nkx = 0, 0
            if cfg.is_masked:
                if mask is None:
                    raise ValueError("cfg.is_masked is set, so a mask is required")
                if cfg.num_masked == 0:
                    cfg.num_masked = int(mask.size)
        else:
            if phi2 is None or traj is None:
                raise ValueError("phi2 and traj are required (the operator is built "
                                 "from the Gram blocks)")
            Ntrajs, Nkx = _check_gram(cfg, phi2, traj, mask)
        # --- Injected kernel (private): Toeplitz only, sized for cfg. ---
        if _phi2_toep is not None:
            if is_nufft:
                raise ValueError("_phi2_toep is only used with method='toeplitz'")
            _check_size(_phi2_toep, int(lib.mr_phi2_toep_size(ctypes.byref(cfg))),
                        "_phi2_toep")
        # --- Devices: converted for mr_op_options. `devs` is a local that
        #     stays referenced until mr_op_create has returned below. ---
        devs, ndev = _devices_arg(devices)
        # The operator's own copy of the (now complete) configuration: a later
        # change to the caller's cfg must not change this operator's sizes.
        self._cfg = MRConfig.from_buffer_copy(cfg)

        # --- Backend dispatch: Metal has its own single-GPU creation path. ---
        if backend() != "cuda":
            self._create_metal(cfg, SEs, phi2, traj, mask, devices, ndev,
                               nufft_opts, _phi2_toep, share_primary)
            return self

        # --- CUDA: options struct, starting from the library defaults so
        #     that fields added to the struct later keep their defaults. ---
        opt = MROpOptions()
        check(lib.mr_op_options_defaults(ctypes.byref(opt)), "mr_op_options_defaults")
        opt.method = OpMethod.parse(method)
        opt.devices = ctypes.cast(devs, ctypes.POINTER(ctypes.c_int)) if devs else None
        opt.n_devices = ndev
        opt.toep_dist = ToepDist.parse(toep_dist)
        opt.flags = OP_SHARE_PRIMARY if share_primary else 0
        # 0 / 0.0 select the library's NUFFT defaults (sigma = 2, method 0).
        opt.nufft_upsampfac = float(nufft_opts.get("upsampfac", 0.0))
        opt.nufft_gpu_method = int(nufft_opts.get("gpu_method", 0))
        # --- Inputs struct, filled positionally in the C field order
        #     (d_SEs, d_phi2, d_traj, Ntrajs, Nkx, d_mask, d_phi2_toep);
        #     _ptr validates each array and yields its raw address. ---
        dev = self._device
        inp = MROpInputs(
            _ptr(SEs, "SEs", "complex64", device=dev),
            _ptr(phi2, "phi2", "complex64", allow_none=_phi2_toep is not None,
                 device=dev),
            _ptr(traj, "traj", "float32", allow_none=_phi2_toep is not None,
                 device=dev),
            int(Ntrajs), int(Nkx),
            _ptr(mask, "mask", "int64", allow_none=True, device=dev),
            _ptr(_phi2_toep, "_phi2_toep", "complex64", allow_none=True, device=dev),
        )
        # Arrays used in place must outlive the operator.
        # (phi2 and traj are not kept: the library always transforms them
        # into operator-owned buffers during mr_op_create.)
        if share_primary:
            self._keep = (SEs, mask, _phi2_toep)
        # --- Create: synchronous; computes the kernel (Toeplitz) or builds
        #     the cufinufft plans (NUFFT) on every device used, and writes
        #     the handle into self._handle. ---
        check(lib.mr_op_create(ctypes.byref(cfg), ctypes.byref(inp),
                               ctypes.byref(opt), ctypes.byref(self._handle)),
              "mr_op_create")
        return self

    def _create_metal(self, cfg, SEs, phi2, traj, mask, devices, ndev,
                      nufft_opts, phi2_toep, share_primary):
        """Metal backend: one GPU; the kernel or the NUFFT run through MLX.

        Toeplitz: the kernel is computed by :func:`calc_toep` (mlx-nufft +
        the library) unless supplied, and handed to the library's
        ``mr_op_create``. NUFFT: the MLX implementation of the reference
        operator (:mod:`mr_aha.nufft`) behind the same interface.

        Args:
            cfg: Completed configuration (``num_masked`` already set).
            SEs: NumPy coil maps.
            phi2: NumPy Gram blocks, or ``None`` with ``phi2_toep`` given.
            traj: NumPy trajectory, or ``None`` with ``phi2_toep`` given.
            mask: NumPy ``int64`` mask or ``None``.
            devices: The caller's original ``devices`` argument.
            ndev: ``n_devices`` from :func:`_devices_arg`.
            nufft_opts: Unused on Metal (mlx-nufft has fixed options).
            phi2_toep: Optional finished kernel.
            share_primary: Whether the library may use the arrays in place.

        Raises:
            ValueError: If ``devices`` asks for anything but the single GPU.
        """
        # --- Device check: Metal has exactly one GPU, ordinal 0. Accept
        #     None, 'all', 0 and [0]. ---
        single = (ndev in (0, OP_ALL_DEVICES)) or \
            (ndev == 1 and list(devices if not isinstance(devices, numbers.Integral)
                                else [devices]) == [0])
        if not single:
            raise ValueError(f"the {backend()} backend has a single GPU; devices "
                             f"must be None, 0, [0] or 'all', got {devices!r}")
        # --- NUFFT method: no library object at all. The MLX reference
        #     implementation is the operator; it needs SEs and phi2 at every
        #     application, so they are kept (always used in place, whatever
        #     share_primary says). info is synthesized to mirror the CUDA
        #     dict for one device. ---
        if self._method == "nufft":
            from .nufft import _MlxNufft  # noqa: PLC0415
            self._impl = _MlxNufft(cfg, traj, cfg.eps)
            self._keep = (SEs, phi2)
            self._info = dict(method="nufft", devices=[0], coil_begin=[0],
                              coil_count=[int(cfg.n_coils)], group=[1],
                              n_split_coils=0, peer_access=False,
                              peer_bandwidth_gbs=0.0, toep_source="none",
                              toep_devices=0, toep_ms=0.0,
                              toep_component_ms=0.0, toep_gather_gbs=0.0,
                              create_ms=0.0)
            return
        # --- Toeplitz method: compute the kernel with the two-stage
        #     calc_toep (mlx-nufft + mr_calc_toep_from_psf) unless supplied. ---
        self._toep_ms = 0.0
        if phi2_toep is None:
            # The library cannot time this part on Metal: time it here.
            import time  # noqa: PLC0415
            t0 = time.perf_counter()
            phi2_toep = calc_toep(cfg, phi2, traj, mask)
            self._toep_ms = (time.perf_counter() - t0) * 1e3
        # --- Hand the finished kernel to the library's single-device
        #     operator (Metal mr_op_create accepts only a supplied kernel).
        #     The kernel is kept here in every case, because when Python
        #     computed it no other reference to it exists. ---
        opt = MROpOptions()
        check(lib.mr_op_options_defaults(ctypes.byref(opt)), "mr_op_options_defaults")
        opt.flags = OP_SHARE_PRIMARY if share_primary else 0
        inp = MROpInputs(_ptr(SEs, "SEs", "complex64"), None, None, 0, 0,
                         _ptr(mask, "mask", "int64", allow_none=True),
                         _ptr(phi2_toep, "phi2_toep", "complex64"))
        self._keep = (SEs, mask, phi2_toep)
        check(lib.mr_op_create(ctypes.byref(cfg), ctypes.byref(inp),
                               ctypes.byref(opt), ctypes.byref(self._handle)),
              "mr_op_create")

    @property
    def config(self) -> MRConfig:
        """The configuration this operator was built from."""
        return self._cfg

    @property
    def method(self) -> str:
        """``'toeplitz'`` or ``'nufft'``."""
        return self._method

    def _check_open(self) -> None:
        """Raise :class:`RuntimeError` when the operator has been closed.

        An operator is open while it has either a C handle or a Metal NUFFT
        delegate.
        """
        if not self._handle and self._impl is None:
            raise RuntimeError("this AhAOp has already been closed")

    def apply(self, x, out=None):
        """Apply :math:`A^H A` to a set of spatial coefficients.

        Args:
            x: ``complex64`` array on the primary device, ``(L, Ny, Nx)``
                (2D) or ``(L, Nz, Ny, Nx)`` (3D/stack).
            out: Optional pre-allocated ``complex64`` output shaped like
                ``x``; must not be ``x``.

        Returns:
            The ``complex64`` array ``AhAx`` (CuPy on CUDA, NumPy on Metal),
            shaped like ``x``. On CUDA the result is ordered on
            ``cfg.stream`` (complete once that stream reaches this point).

        Raises:
            RuntimeError: If the operator has been closed.
            ValueError: If ``x`` or ``out`` has the wrong size or is not on
                the operator's primary device.
            MRError: If the library reports a failure.

        Note:
            ``out is x`` is not detected here; the library requires that
            they do not alias.
        """
        # --- Validate against the operator's private configuration. ---
        self._check_open()
        xp = _xp()
        _check_size(x, int(lib.mr_x_size(ctypes.byref(self._cfg))), "x")
        if out is not None:
            _check_size(out, x.size, "out")
        # --- Metal NUFFT: run the MLX reference with the kept SEs/phi2. ---
        if self._impl is not None:
            SEs, phi2 = self._keep
            return self._impl.apply(x, SEs, phi2, out=out)
        # --- Library operator: allocate the output (fully overwritten) on
        #     the primary device and execute; asynchronous on CUDA, ordered on
        #     cfg.stream. ---
        dev = self._device
        if out is None:
            with _on(dev):
                out = xp.empty(x.shape, dtype=xp.complex64)
        check(
            lib.mr_op_execute(self._handle, _ptr(x, "x", "complex64", device=dev),
                              _ptr(out, "out", "complex64", device=dev)),
            "mr_op_execute",
        )
        return out

    # ``op(x)`` is the same as ``op.apply(x)``.
    __call__ = apply

    @property
    def info(self) -> dict:
        """How the operator was built and distributes the work.

        Returns:
            A dictionary with ``method``; ``devices`` (CUDA ordinals, primary
            first), ``coil_begin`` / ``coil_count`` (whole coils per device),
            ``group`` (Toeplitz: coils per group on each device; NUFFT: 1),
            ``n_split_coils`` (Toeplitz remainder coils split by rank),
            ``peer_access``, ``peer_bandwidth_gbs``; how the kernel was
            obtained: ``toep_source`` (``'broadcast'``: the primary computed
            it, and copied it to any other GPU, ``'split'``: every GPU
            computed a share and the shares were exchanged, ``'replicate'``:
            every GPU computed it itself, ``'supplied'``, or ``'none'`` for
            the NUFFT method), ``toep_devices``, ``toep_ms`` (time of
            computing and distributing it), ``toep_component_ms`` (GPU time
            per triangular component), ``toep_gather_gbs`` (measured
            concurrent receive bandwidth); and ``create_ms`` (whole
            creation).

        Raises:
            RuntimeError: If the operator has been closed.
            MRError: If ``mr_op_info`` fails.
        """
        self._check_open()
        # --- Metal NUFFT: return a copy of the synthesized dict. ---
        if self._impl is not None:
            return dict(self._info)
        # --- Metal Toeplitz with a Python-computed kernel: the library saw a
        #     supplied kernel, so its kernel fields are overridden below with
        #     the Python timing and reported as computed by the one GPU. On
        #     CUDA _toep_ms is never set and metal_ms is 0. ---
        metal_ms = getattr(self, "_toep_ms", 0.0)
        # --- Query the C struct and convert it to plain Python types, keeping
        #     only the first n_devices entries of the per-device arrays. ---
        inf = MROpInfo()
        check(lib.mr_op_info(self._handle, ctypes.byref(inf)), "mr_op_info")
        n = inf.n_devices
        return dict(
            method=OpMethod._TO_STR.get(int(inf.method), "unknown"),
            devices=list(inf.devices[:n]),
            coil_begin=list(inf.coil_begin[:n]),
            coil_count=list(inf.coil_count[:n]),
            group=list(inf.group[:n]),
            n_split_coils=int(inf.n_split_coils),
            peer_access=bool(inf.peer_access),
            peer_bandwidth_gbs=float(inf.peer_bandwidth_gbs),
            toep_source=("broadcast" if metal_ms else
                         OP_TOEP_SOURCES.get(int(inf.toep_source), "unknown")),
            toep_devices=1 if metal_ms else int(inf.toep_devices),
            toep_ms=metal_ms or float(inf.toep_ms),
            toep_component_ms=float(inf.toep_component_ms),
            toep_gather_gbs=float(inf.toep_gather_gbs),
            create_ms=float(inf.create_ms),
        )

    def kernel(self, k: int = 0):
        """The Toeplitz kernel ``phi2_toep`` the operator holds on its
        ``k``-th device (``mr_op_kernel``).

        The array is a read-only *view* of memory owned by the operator: it
        keeps the operator object alive, but becomes invalid when the
        operator is closed, and must not be modified. Copy it to keep it.

        Args:
            k: Device index, ``0 <= k < len(info['devices'])``; 0 is the
                primary device. The array lives on ``info['devices'][k]``.

        Returns:
            A ``complex64`` array shaped like :func:`phi2_toep_shape`.

        Raises:
            RuntimeError: If the operator has been closed.
            MRError: For a NUFFT operator (no kernel) or ``k`` out of range.
        """
        self._check_open()
        # --- Metal NUFFT has no C handle: raise the same error the library
        #     returns for a CUDA NUFFT operator (-7 = MR_ERR_UNSUPPORTED). ---
        if self._impl is not None:
            raise MRError(-7, "mr_op_kernel: a NUFFT operator has no kernel")
        # --- Borrowed pointer to device k's copy, and its row-major shape
        #     and element count (8 bytes per complex64). ---
        ptr = ctypes.c_void_p()
        check(lib.mr_op_kernel(self._handle, int(k), ctypes.byref(ptr)),
              "mr_op_kernel")
        shape = phi2_toep_shape(self._cfg)
        size = int(lib.mr_phi2_toep_size(ctypes.byref(self._cfg)))
        # --- Metal: wrap the unified-memory address in a read-only NumPy
        #     view (no copy). Note that this view does not reference the
        #     operator, so the caller must keep the operator open. ---
        if backend() != "cuda":
            import numpy  # noqa: PLC0415
            buf = (ctypes.c_char * (size * 8)).from_address(ptr.value)
            arr = numpy.frombuffer(buf, dtype=numpy.complex64).reshape(shape)
            arr.flags.writeable = False
            return arr
        # --- CUDA: wrap the device pointer in a CuPy array without copying.
        #     UnownedMemory records `self` as owner (keeping the Python object
        #     alive) and the device the memory lives on. CuPy arrays have no
        #     read-only flag, so "must not be modified" is not enforced. ---
        cp = _cupy()
        dev = self.info["devices"][int(k)]
        mem = cp.cuda.UnownedMemory(ptr.value, size * 8, self, device_id=dev)
        return cp.ndarray(shape, dtype=cp.complex64,
                          memptr=cp.cuda.MemoryPointer(mem, 0))

    def close(self) -> None:
        """Release the operator and everything it holds on every GPU.
        Idempotent.

        Any array previously returned by :meth:`kernel` becomes invalid.
        """
        # --- Library operator: mr_op_destroy waits for in-flight work, then
        #     frees every device's buffers; reset the handle to NULL so a
        #     second close (or __del__) is a no-op. ---
        if self._handle:
            lib.mr_op_destroy(self._handle)
            self._handle = ctypes.c_void_p()
        # --- Metal NUFFT delegate: drop its plans. ---
        if self._impl is not None:
            self._impl.close()
            self._impl = None
        # --- Release the references to the caller's arrays only now, after
        #     the library has stopped using them. ---
        self._keep = ()

    def __enter__(self) -> "AhAOp":
        """Context-manager entry: return the operator itself."""
        return self

    def __exit__(self, *exc) -> None:
        """Context-manager exit: :meth:`close`; exceptions propagate."""
        self.close()

    def __del__(self):
        """Finalizer: best-effort :meth:`close` when the object is collected.

        Errors are swallowed because at interpreter shutdown the library or
        module globals may already be gone.
        """
        try:
            self.close()
        except Exception:  # pragma: no cover - interpreter shutdown
            pass


def create_op(cfg: MRConfig, SEs, phi2, traj, mask=None, **kwargs) -> AhAOp:
    """Create the :math:`A^H A` operator; alias of :meth:`AhAOp.create_op`.

    Args:
        cfg: Configuration from :func:`make_config`.
        SEs: Sensitivity maps, see :meth:`AhAOp.create_op`.
        phi2: Gram blocks, see :meth:`AhAOp.create_op`.
        traj: Trajectory, see :meth:`AhAOp.create_op`.
        mask: Mask (Toeplitz, masked configurations only).
        **kwargs: ``method``, ``devices``, ``toep_dist``, ``share_primary``,
            ``nufft_opts``; see :meth:`AhAOp.create_op`.

    Returns:
        The operator, an :class:`AhAOp`.

    Raises:
        ValueError, MRError, ImportError: See :meth:`AhAOp.create_op`.
    """
    return AhAOp.create_op(cfg, SEs, phi2, traj, mask, **kwargs)
