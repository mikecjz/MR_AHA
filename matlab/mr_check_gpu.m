function mr_check_gpu(fn, varargin)
%MR_CHECK_GPU  Refuse gpuArray arguments whose GPU is no longer selected.
%   MR_CHECK_GPU(FN, NAME1, A1, NAME2, A2, ...) raises the error
%   'MR_AHA:FN:deviceChanged' when a gpuArray Ak no longer exists on the GPU:
%   it was created before gpuDevice(k) selected another GPU, or before
%   reset(gpuDevice). MATLAB keeps every valid gpuArray on its current
%   gpuDevice, so this is how an argument can come from another GPU. Other
%   arguments (host arrays, []) pass.
%
%   Used by CALC_TOEP, CALC_MASK, AHA_TOEPLITZ and MR_AHA.CREATE_OP before
%   they touch their inputs; MATLAB would otherwise raise its own
%   'parallel:gpu:array:InvalidData'.
%
%   See also EXISTSONGPU, GPUDEVICE.

    for k = 1:2:numel(varargin)
        a = varargin{k + 1};
        if isa(a, 'gpuArray') && ~existsOnGPU(a)
            error(['MR_AHA:' fn ':deviceChanged'], ...
                  ['%s is a gpuArray of a GPU that is no longer selected: ' ...
                   'gpuDevice changed or was reset after it was created. ' ...
                   'Create it again on the current gpuDevice (%d).'], ...
                  varargin{k}, gpuDevice().Index);
        end
    end
end
