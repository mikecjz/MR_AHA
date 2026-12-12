function config = mr_default_config(traj_type, n_dim, L, varargin)
%MR_DEFAULT_CONFIG  Build a config struct for MR_AHA, AHA_TOEPLITZ and
%   CALC_TOEP.
%
%   config = MR_DEFAULT_CONFIG(traj_type, n_dim, L)
%   config = MR_DEFAULT_CONFIG(traj_type, n_dim, L, 'Name', Value, ...)
%
%   INPUTS
%     traj_type  '2D', '3D' or 'stack'.
%     n_dim      [Nx Ny] for '2D', [Nx Ny Nz] for '3D' and 'stack'.
%     L          number of ranks.
%
%   NAME-VALUE PAIRS
%     'phi2_dim'       upsampled Toeplitz size. Defaults to 2*n_dim, except
%                      along kz of a 'stack' trajectory where Mz = Nz because
%                      that direction is already Cartesian.
%     'triangulation'  'lower' (default) or 'upper'.
%     'is_masked'      false (default) or true.
%     'n_coils'        left empty by default and inferred from size(SEs).
%     'eps'            NUFFT tolerance for CALC_TOEP, MR_AHA (both
%                      methods) and AHA_CUFINUFFT, default 1e-6.
%     'mask_radius'    neighborhood radius of CALC_MASK in upsampled grid
%                      cells (locations within this many cells of a sample
%                      are kept), default 2.
%     'mem_fraction'   share of free GPU memory CALC_TOEP and MR_AHA may
%                      use for their working buffers, default 0.5.
%     'gpu_device_id'  -1 (default) keeps MATLAB's currently selected GPU.
%                      Any other value must be that GPU's CUDA ordinal
%                      (gpuDevice().Index - 1), because gpuArrays live on
%                      the current gpuDevice: CALC_TOEP, CALC_MASK and
%                      AHA_TOEPLITZ raise 'MR_AHA:<function>:wrongDevice'
%                      otherwise. (MR_AHA ignores it: its primary GPU is
%                      always the current gpuDevice; see its 'devices'
%                      argument.)
%     'verbose'        false (default).
%
%   OUTPUT
%     config     struct with the fields traj_type (lower case), n_dim, L,
%                triangulation (lower case), phi2_dim, is_masked, eps,
%                mask_radius, mem_fraction, gpu_device_id and verbose, all
%                numeric values as double (is_masked logical). n_coils is
%                added only when given; num_masked is never set here (the
%                wrappers set it from the mask). The MEX gateways read this
%                struct into the library's mr_config.
%
%   EXAMPLE
%     config = mr_default_config('stack', [256 256 64], 16);
%     op     = mr_aha.create_op(SEs, phi2, traj, config);
%     AhAx   = op * x;
%
%     % the same with the low-level primitives:
%     Om     = calc_toep(phi2, traj, config);
%     AhAx   = AhA_Toeplitz(x, SEs, Om, config);
%
%     % masked operator, mask derived from the trajectory:
%     config = mr_default_config('stack', [256 256 64], 16, 'is_masked', true);
%     [Om, mask] = calc_toep(phi2, traj, config);
%     AhAx   = AhA_Toeplitz(x, SEs, Om, config, mask);
%
%   See also MR_AHA, AHA_TOEPLITZ, CALC_TOEP, CALC_MASK, AHA_CUFINUFFT.

%   Author: Junzhou Chen (junzhou@chen.engineer)

    % ---- Name-value options ----------------------------------------------
    % Defaults mirror mr_config_defaults of the C library, except
    % gpu_device_id = -1 so the MEX files run on MATLAB's current gpuDevice
    % (where its gpuArrays live) instead of forcing device 0.
    p = inputParser();
    p.addParameter('phi2_dim', []);
    p.addParameter('triangulation', 'lower');
    p.addParameter('is_masked', false);
    p.addParameter('n_coils', []);
    p.addParameter('eps', 1e-6);
    p.addParameter('mask_radius', 2);
    p.addParameter('mem_fraction', 0.5);
    p.addParameter('gpu_device_id', -1);
    p.addParameter('verbose', false);
    p.parse(varargin{:});
    opt = p.Results;

    % ---- Trajectory type and image size ------------------------------------
    % n_dim is stored as a double row vector. The trajectory type fixes the
    % number of spatial axes, which n_dim must match exactly.
    n_dim = double(n_dim(:)).';
    switch lower(traj_type)
        case '2d',    n_spatial = 2;
        case '3d',    n_spatial = 3;
        case 'stack', n_spatial = 3;
        otherwise
            error('MR_AHA:config:trajType', ...
                  'traj_type must be ''2D'', ''3D'' or ''stack''.');
    end
    if numel(n_dim) ~= n_spatial
        error('MR_AHA:config:nDim', ...
              'n_dim must have %d entries for traj_type ''%s''.', ...
              n_spatial, traj_type);
    end

    % ---- Upsampled (Toeplitz) grid -----------------------------------------
    % Twofold oversampling per non-Cartesian axis is the standard Toeplitz
    % embedding size; an explicit phi2_dim is taken as given (the library
    % validates it).
    if isempty(opt.phi2_dim)
        phi2_dim = 2 * n_dim;
        if strcmpi(traj_type, 'stack')
            % kz is fully sampled and Cartesian, so it is never upsampled.
            phi2_dim(3) = n_dim(3);
        end
    else
        phi2_dim = double(opt.phi2_dim(:)).';
    end

    % ---- Assemble the struct ------------------------------------------------
    % Strings are lower-cased (the MEX parser also lower-cases them) and
    % numeric values are stored as double; is_masked stays logical.
    config = struct( ...
        'traj_type',       lower(traj_type), ...
        'n_dim',           n_dim, ...
        'L',               double(L), ...
        'triangulation',   lower(opt.triangulation), ...
        'phi2_dim',        phi2_dim, ...
        'is_masked',       logical(opt.is_masked), ...
        'eps',             double(opt.eps), ...
        'mask_radius',     double(opt.mask_radius), ...
        'mem_fraction',    double(opt.mem_fraction), ...
        'gpu_device_id',   double(opt.gpu_device_id), ...
        'verbose',         double(opt.verbose));

    % n_coils stays absent unless given, so every consumer infers it from
    % the trailing dimension of SEs.
    if ~isempty(opt.n_coils), config.n_coils = double(opt.n_coils); end
end
