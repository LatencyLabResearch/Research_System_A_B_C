-- Linux x86_64 / arm64 monotonic clock; never label a coarse fallback as sub-ms evidence.
local M={resolution='monotonic_ns'}
local ok,fn=pcall(function()
    local ffi=require 'ffi'
    ffi.cdef[[typedef struct {long tv_sec; long tv_nsec;} c_timespec; int clock_gettime(int, c_timespec *);]]
    local t=ffi.new('c_timespec[1]')
    return function()
        if ffi.C.clock_gettime(1,t)~=0 then error('clock_gettime failed') end
        return tonumber(t[0].tv_sec)*1000+tonumber(t[0].tv_nsec)/1000000
    end
end)
if ok then
    local tested=pcall(fn)
    if tested then M.ms=fn; return M end
end
M.resolution='ngx_ms'; M.ms=function() ngx.update_time(); return ngx.now()*1000 end
return M
