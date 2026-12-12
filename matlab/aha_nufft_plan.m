classdef aha_nufft_plan < handle
%AHA_NUFFT_PLAN  Reusable NUFFT-based A'A reference operator (no Toeplitz).
%
%   plan = AHA_NUFFT_PLAN(traj, config)
%   plan = AHA_NUFFT_PLAN(traj, config, 'Name', Value, ...)
%   AhAx = plan.apply(x, SEs, phi2)
%   AhAx = plan.execute(x, SEs, phi2)      % alias of apply
%
%   Creates one type-2 (image -> k-space, sign -1) and one type-1 (k-space ->
%   image, sign +1) single-precision cufinufft plan for the trajectory and
%   sorts the non-uniform points once, so that APPLY can be called many times
%   (e.g. inside conjugate gradient) without any planning cost. Each plan
%   transforms all L ranks of one coil in a single batched call; for a
%   'stack' trajectory the batch is L*Nz, one 2D transform per kz plane and
%   rank.
%
%   APPLY evaluates the forward normal operator coil by coil:
%
%       im = x .* SEs(:,:,..,c)                 % broadcast over the L ranks
%       k  = type-2 NUFFT(im)                   % image -> k-space, sign -1
%       k  = k * phi2                           % one L-by-L block per readout,
%                                               % rank row vector from the right
%       im = type-1 NUFFT(k)                    % k-space -> image, sign +1
%       AhAx = AhAx + im .* conj(SEs(:,:,..,c))
%
%   Both NUFFTs are unnormalized, the convention reproduced by the Toeplitz
%   kernel of CALC_TOEP, so APPLY and AHA_TOEPLITZ agree to within the NUFFT
%   tolerance. For a 'stack' trajectory the image is first transformed along
%   z (centered, unnormalized FFT), the 2D NUFFT pair is applied to every kz
%   plane with the Gram block of that kz, and the result is transformed back
%   (unnormalized inverse FFT). The centering is realized by a phase
%   modulation folded into the coil map rather than by fftshift copies.
%
%   ROLE: this is the independent REFERENCE of the NUFFT route, not the
%   production implementation. No MR_AHA library code is involved: the
%   NUFFTs come from cufinufft's own MATLAB interface (CUFINUFFT_PLAN) and
%   everything else is gpuArray code. The tests use it to validate
%   MR_AHA.CREATE_OP(..., 'method', 'nufft'), which evaluates the same
%   operator inside the library (cufinufft's C API, multi-GPU if asked, no
%   MATLAB per-coil loop). Use that operator in reconstructions.
%
%   With the Metal backend (Apple silicon, see MR_BACKEND) the plan wraps the
%   Python reference operator mr_aha.aha_nufft_plan (MLX + mlx-nufft), APPLY
%   takes ordinary arrays, and the cufinufft options are ignored.
%
%   CONSTRUCTOR INPUTS
%     traj    real gpuArray [Ntrajs, Nkx, ndim], radians in [-pi, pi), the same
%             array passed to CALC_TOEP. ndim = 2 for '2D'/'stack', 3 for '3D'.
%     config  struct from MR_DEFAULT_CONFIG; uses .traj_type, .n_dim, .L and
%             .eps (default 1e-6).
%
%   NAME-VALUE PAIRS
%     'type1_opts'  struct of cufinufft options for the type-1 (adjoint) plan
%                   only, e.g. struct('gpu_method', 1).
%     'type2_opts'  same for the type-2 (forward) plan.
%     Any other name is a cufinufft option (e.g. 'gpu_method', 'upsampfac',
%     'gpu_maxbatchsize') forwarded to both plans. 'upsampfac' defaults to 2
%     and 'modeord' is always 0 (centered modes, the library convention).
%     'gpu_device_id' is always MATLAB's current gpuDevice (see DEVICE).
%
%   DEVICE
%     The plan is bound to MATLAB's current gpuDevice at construction (its
%     index is the read-only property DEVICE). cufinufft does not follow the
%     current CUDA device, and its own default is device 0, so the plan
%     passes the current device to cufinufft explicitly; a 'gpu_device_id'
%     given by the caller is overridden. APPLY raises
%     'MR_AHA:nufft:deviceChanged' when another gpuDevice is selected, and
%     'MR_AHA:nufft:deviceReset' after reset(gpuDevice) or after the plan's
%     device was deselected and selected again. Build a new plan then.
%     Deleting such a plan only drops it: its GPU memory went with the
%     reset.
%
%   APPLY INPUTS
%     x       complex single gpuArray, [Nx, Ny, L] ('2D') or [Nx, Ny, Nz, L].
%     SEs     complex single gpuArray, [Nx, Ny, Ncoils] or [Nx, Ny, Nz, Ncoils].
%     phi2    complex single gpuArray of Gram blocks Phi*Phi' (Phi is the
%             rank-by-time basis Phi_rt, and the block of a readout is
%             Phi_rt(:,idx)*Phi_rt(:,idx)'),
%               [Ntrajs, L, L]        '2D' / '3D'
%               [Ntrajs, Nkz, L, L]   'stack' (centered kz order, Nkz == Nz)
%             Blocks stored [L, L, Ntrajs, Nz] are permute(Phi2, [3 4 1 2])
%             (fftshift along kz if needed).
%   Host inputs are moved to the GPU.
%
%   APPLY OUTPUT
%     AhAx    complex single gpuArray, the same size as x.
%
%   The block-diagonal product: the L rank coefficients of a k-space sample
%   form a row vector multiplied from the right by the Gram block,
%   k(1,:) <- k(1,:) * Phi2, i.e. k_l <- sum_m k_m Phi2(m, l). It is
%   evaluated with PAGEMTIMES, one Nkx-by-L times L-by-L product per readout,
%   which avoids materializing the [Ntrajs, Nkx, L, L] broadcast intermediate.
%
%   DELETE(plan), or clearing the last reference, frees the cufinufft plans.
%
%   Example:
%     plan = aha_nufft_plan(traj, config);          % once per trajectory
%     for it = 1:n_iter
%         AhAx = plan.apply(x, SEs, phi2);          % every application
%     end
%
%   See also AHA_CUFINUFFT, MR_AHA, AHA_TOEPLITZ, CALC_TOEP, CUFINUFFT_PLAN.

%   Author: Junzhou Chen (junzhou@chen.engineer)

    % Geometry of the plan, readable by the caller (fixed at construction).
    properties (SetAccess = private)
        traj_type   % '2d', '3d' or 'stack'
        L           % number of ranks
        img_dim     % image grid, [Nx Ny] or [Nx Ny Nz]
        Ntrajs      % number of readouts
        Nkx         % samples per readout
        device      % gpuDevice index (1-based) the plan is bound to (CUDA)
    end

    % Backend state. On CUDA, t1/t2 are cufinufft_plan objects whose points
    % are already set; on Metal only py is used.
    properties (Access = private)
        backend = 'cuda'
        ntr         % transforms per NUFFT call
        t1          % type-1 cufinufft plan
        t2          % type-2 cufinufft plan
        zmod        % stack: z modulation that centers the z FFT
        sentinel    % gpuArray on the plan's device; cleared by a reset
        py          % Metal: the Python mr_aha.aha_nufft_plan
    end

    methods
        function obj = aha_nufft_plan(traj, config, varargin)
            % Fields shared by both backends.
            obj.traj_type = lower(config.traj_type);
            obj.L         = double(config.L);

            if strcmp(mr_backend(), 'metal')
                % Apple silicon: the Python reference operator (MLX + mlx-nufft).
                if isa(traj, 'gpuArray'), traj = gather(traj); end
                mr = mr_python();
                obj.backend = 'metal';
                obj.py = mr.aha_nufft_plan(mr_py_config(config), ...
                                           mr_to_numpy(single(traj), 3));
                return
            end

            % CUDA: bind the plan to MATLAB's current gpuDevice. cufinufft
            % ignores the current CUDA device (it switches to
            % opts.gpu_device_id, default 0), so its ordinal (Index - 1, also
            % under CUDA_VISIBLE_DEVICES) is passed explicitly below.
            % The sentinel lets APPLY detect a reset of that device.
            dev = gpuDevice();
            obj.device   = dev.Index;
            obj.sentinel = gpuArray(true);

            % CUDA: the reference relies on cufinufft's own MATLAB interface,
            % which is an optional build product (not part of the MR_AHA MEX
            % files), so check for it with an actionable message.
            if exist('cufinufft_plan', 'file') ~= 2
                error('MR_AHA:nufft:noCufinufft', ...
                      ['cufinufft''s MATLAB interface is not on the path. Build it ' ...
                       'with -DMR_AHA_BUILD_CUFINUFFT_MATLAB=ON and addpath the ' ...
                       'folder holding cufinufft.mexa64.']);
            end

            % cufinufft options: single precision, centered mode ordering
            % (modeord 0, matching the library's centered arrays) and
            % upsampfac 2. 'type1_opts' / 'type2_opts' apply to one plan only;
            % every other name-value pair goes to both. MR_MERGE re-imposes
            % floatprec, modeord and gpu_device_id, so callers cannot
            % override them.
            opts = struct('floatprec', 'single', 'modeord', 0, 'upsampfac', 2.0);
            o1 = struct();
            o2 = struct();
            for i = 1:2:numel(varargin)
                switch varargin{i}
                    case 'type1_opts', o1 = varargin{i+1};
                    case 'type2_opts', o2 = varargin{i+1};
                    otherwise,         opts.(varargin{i}) = varargin{i+1};
                end
            end
            opts1 = mr_merge(opts, o1, obj.device - 1);
            opts2 = mr_merge(opts, o2, obj.device - 1);

            % cufinufft_plan.setpts takes single gpuArrays.
            if ~isa(traj, 'gpuArray'), traj = gpuArray(traj); end
            traj = single(traj);

            % Image size, and the NUFFT tolerance: config.eps if given, else 1e-6.
            n_dim = double(config.n_dim(:)).';
            tol   = 1e-6;
            if isfield(config, 'eps') && ~isempty(config.eps), tol = config.eps; end

            % Per trajectory family: the image grid, the NUFFT mode grid, the
            % batch size ntr (transforms per call) and the NUFFT dimension.
            % 2D/3D batch the L ranks of one coil; 'stack' runs a 2D NUFFT on
            % each of the Nz kz planes of each rank, so its batch is L*Nz.
            obj.Ntrajs = size(traj, 1);
            obj.Nkx    = size(traj, 2);
            switch obj.traj_type
                case '2d'
                    obj.img_dim = n_dim(1:2);
                    modes       = n_dim(1:2);
                    obj.ntr     = obj.L;
                    ndim        = 2;
                case '3d'
                    obj.img_dim = n_dim(1:3);
                    modes       = n_dim(1:3);
                    obj.ntr     = obj.L;
                    ndim        = 3;
                case 'stack'
                    % kz is Cartesian: a 2D NUFFT for every kz plane of every rank.
                    obj.img_dim = n_dim(1:3);
                    modes       = n_dim(1:2);
                    obj.ntr     = obj.L * n_dim(3);
                    ndim        = 2;
                otherwise
                    error('MR_AHA:nufft:trajType', ...
                          'config.traj_type must be ''2D'', ''3D'' or ''stack''.');
            end
            % The trajectory must have one coordinate per NUFFT dimension.
            if size(traj, 3) ~= ndim
                error('MR_AHA:nufft:traj', 'traj must be [Ntrajs, Nkx, %d].', ndim);
            end

            % The points are ordered with the trajectory index fastest, matching
            % the [Ntrajs, Nkx] layout of the k-space data and of phi2.
            xj = reshape(traj(:, :, 1), [], 1);
            yj = reshape(traj(:, :, 2), [], 1);
            if ndim == 3, zj = reshape(traj(:, :, 3), [], 1); else, zj = []; end

            % Plan both transforms once and sort the points once per plan
            % (setpts), so APPLY only executes. Type 2 (forward) uses sign -1,
            % type 1 (adjoint) sign +1; neither is normalized.
            obj.t2 = cufinufft_plan(2, modes, -1, obj.ntr, tol, opts2);
            obj.t2.setpts(xj, yj, zj);
            obj.t1 = cufinufft_plan(1, modes, +1, obj.ntr, tol, opts1);
            obj.t1.setpts(xj, yj, zj);

            % Stack: image-domain modulation exp(2i*pi*c*n/Nz), c = floor(Nz/2),
            % which turns a plain FFT along z into the centered one. The
            % k-dependent phases of the centered transform cancel between the
            % forward and adjoint directions because phi2 is diagonal in kz, so
            % this is all that is needed; APPLY folds it into the coil map.
            if strcmp(obj.traj_type, 'stack')
                Nz = n_dim(3);
                obj.zmod = gpuArray(reshape(single(exp(2i * pi * floor(Nz / 2) * ...
                                            (0:Nz-1) / Nz)), 1, 1, Nz));
            end
        end

        function AhAx = apply(obj, x, SEs, phi2)
            %APPLY  AhAx = plan.apply(x, SEs, phi2); see AHA_NUFFT_PLAN.
            if strcmp(obj.backend, 'metal')
                % Apple silicon: Python reference operator, ordinary arrays.
                % Inputs become complex64 host arrays in the Python package's
                % row-major layout (MR_TO_NUMPY); a stack's phi2 has 4 dimensions.
                cs = @(a) complex(single(gather(a)));
                stack = strcmp(obj.traj_type, 'stack');
                AhAx = mr_from_numpy(obj.py.apply(mr_to_numpy(cs(x)), ...
                                                  mr_to_numpy(cs(SEs)), ...
                                                  mr_to_numpy(cs(phi2), 3 + stack)));
                AhAx = reshape(AhAx, size(x));
                return
            end

            % The cufinufft plans live on the plan's device: refuse to run
            % them with another device selected, or after that device was
            % reset (their memory is gone).
            dev = gpuDevice();
            if dev.Index ~= obj.device
                error('MR_AHA:nufft:deviceChanged', ...
                      ['this aha_nufft_plan was created on gpuDevice(%d), but the ' ...
                       'current device is gpuDevice(%d). Build a new plan on the ' ...
                       'current device.'], obj.device, dev.Index);
            end
            if ~existsOnGPU(obj.sentinel)
                error('MR_AHA:nufft:deviceReset', ...
                      ['gpuDevice(%d) has been reset or deselected since this ' ...
                       'aha_nufft_plan was created. Build a new plan.'], obj.device);
            end

            % Local copies of the geometry for readability.
            L      = obj.L;
            img    = obj.img_dim;
            Ntrajs = obj.Ntrajs;
            Nkx    = obj.Nkx;
            nvox   = prod(img);
            stack  = strcmp(obj.traj_type, 'stack');

            % Host inputs are moved to the GPU (cufinufft's MATLAB interface
            % accepts gpuArrays only), as AHA_TOEPLITZ does.
            x    = reshape(gpuArray(single(x)), [img, L]);
            nc   = numel(SEs) / nvox;
            SEs  = reshape(gpuArray(single(SEs)), [nvox, nc]);
            phi2 = gpuArray(single(phi2));

            % Rearrange the Gram blocks once into L-by-L pages so that
            % pagemtimes(k_page, P_page) = k_page * Phi2, with the rank
            % coefficients of each sample along the rows of k_page.
            if stack
                Nz = img(3);
                P  = permute(reshape(phi2, [Ntrajs, Nz, L, L]), [3 4 1 2]); % [m l t z]
            else
                P  = permute(reshape(phi2, [Ntrajs, L, L]), [2 3 1]);       % [m l t]
            end

            % Accumulate A'A x = sum over coils of S_c^H F^H (Phi2) F S_c x,
            % one coil at a time to bound the memory of the intermediates.
            AhAx = zeros([img, L], 'like', x);
            for c = 1:nc
                % 1. Coil sensitivity, broadcast over the ranks. For a stack it
                %    also carries the z modulation that centers the z FFT, so
                %    no fftshift copies are needed.
                se = reshape(SEs(:, c), img);
                if stack, se = se .* obj.zmod; end
                im = x .* se;

                % 2. Stack only: unnormalized FFT along z.
                if stack
                    im = fft(im, [], 3);
                end

                % 3. Type-2 NUFFT: [Ntrajs*Nkx, ntr]. Only numel(im) is
                %    checked, and [Nx,Ny,Nz,L] is already [Nx,Ny,Nz*L] in
                %    memory for a stack.
                k = obj.t2.execute(im);
                clear im

                % 4. Block-diagonal multiplication, one L-by-L block per readout.
                if stack
                    k = permute(reshape(k, [Ntrajs, Nkx, Nz, L]), [2 4 1 3]);  % [kx m t z]
                    k = pagemtimes(k, P);                                       % [kx l t z]
                    k = permute(k, [3 1 4 2]);                                  % [t kx z l]
                else
                    k = permute(reshape(k, [Ntrajs, Nkx, L]), [2 3 1]);         % [kx m t]
                    k = pagemtimes(k, P);                                       % [kx l t]
                    k = permute(k, [3 1 2]);                                    % [t kx l]
                end

                % 5. Type-1 NUFFT back onto the image grid.
                im = reshape(obj.t1.execute(reshape(k, [], obj.ntr)), [img, L]);
                clear k

                % 6. Stack only: unnormalized inverse FFT along z.
                if stack
                    im = ifft(im, [], 3) * Nz;
                end

                % 7. Adjoint coil sensitivity (and z demodulation), accumulated.
                AhAx = AhAx + im .* conj(se);
                clear im se
            end
        end

        function AhAx = execute(obj, x, SEs, phi2)
            %EXECUTE  Alias of APPLY.
            AhAx = obj.apply(x, SEs, phi2);
        end

        function delete(obj)
            %DELETE  Free the cufinufft plans.

            % Release whatever this backend created; the fields are empty for
            % the other backend. After reset(gpuDevice), or once another
            % gpuDevice was selected, the plans' CUDA context is gone and
            % cufinufft's destroy would free dangling handles and crash
            % MATLAB: mark them destroyed instead (an empty mwptr is
            % cufinufft_plan's own "already destroyed").
            if ~isempty(obj.t1) && ~existsOnGPU(obj.sentinel)
                if isvalid(obj.t1), obj.t1.mwptr = ''; end
                if isvalid(obj.t2), obj.t2.mwptr = ''; end
            end
            if ~isempty(obj.t1) && isvalid(obj.t1), delete(obj.t1); end
            if ~isempty(obj.t2) && isvalid(obj.t2), delete(obj.t2); end
            if ~isempty(obj.py), obj.py.close(); end
        end
    end
end

function o = mr_merge(o, extra, device_id)
%MR_MERGE  Overlay the fields of struct extra onto struct o, then impose the
%   options the plan depends on: single precision, centered modes and the
%   CUDA ordinal device_id of the plan's device.
    f = fieldnames(extra);
    for i = 1:numel(f)
        o.(f{i}) = extra.(f{i});
    end
    o.floatprec     = 'single';
    o.modeord       = 0;
    o.gpu_device_id = device_id;
end
