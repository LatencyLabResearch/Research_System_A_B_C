-- Shared, lock-serialized circuit breaker. State is shared by OpenResty workers.
local M={}
local d=ngx.shared.routing_state
local clock=require 'clock'
local unpack=unpack
local function pack(...) return {n=select('#',...),...} end
local function cfg(name,default) return tonumber(os.getenv(name)) or default end
local function locked(fn)
    local deadline=clock.ms()+20
    while not d:add('circuit_lock',true,0.1) do
        if clock.ms()>=deadline then return nil,'circuit_lock_busy' end
        ngx.sleep(0.001)
    end
    local result=pack(pcall(fn))
    d:delete('circuit_lock')
    if not result[1] then ngx.log(ngx.ERR,'circuit lock operation failed: ',result[2]);return nil,'circuit_state_error' end
    return unpack(result,2,result.n)
end
local function current() return d:get('circuit_state') or 'CLOSED' end
function M.is_service_failure(reason)
    if reason=='local_admission_rejected' or reason=='circuit_lock_busy' or reason=='circuit_open'
        or reason=='circuit_probe_busy' or reason=='inference_overloaded' or reason=='inference_queued_expired'
        or reason=='invalid_features' or reason=='unsupported_endpoint'
        or reason=='stale_telemetry' or reason=='missing_telemetry' then return false end
    return true
end
local function next_token(probe)
    local sequence=d:incr('circuit_sequence',1,0)
    if not sequence then return nil end
    return {generation=d:get('circuit_generation') or 0,sequence=sequence,probe=probe}
end
function M.admit()
    return locked(function()
        local s=current();local now=clock.ms()
        if s=='OPEN' then
            if now < (d:get('circuit_until') or 0) then return nil,'circuit_open',s,d:get('circuit_failures') or 0 end
            d:set('circuit_state','HALF_OPEN');d:set('circuit_probe_count',0);s='HALF_OPEN'
            ngx.log(ngx.WARN,'inference circuit transition OPEN -> HALF_OPEN')
        end
        if s=='HALF_OPEN' then
            local n=d:get('circuit_probe_count') or 0
            if n>=cfg('C_CIRCUIT_HALF_OPEN_MAX_PROBES',1) then return nil,'circuit_probe_busy',s,d:get('circuit_failures') or 0 end
            d:set('circuit_probe_count',n+1)
            local token=next_token(true)
            if not token then d:set('circuit_probe_count',n);return nil,'circuit_state_error',s,d:get('circuit_failures') or 0 end
            return token,nil,s,d:get('circuit_failures') or 0
        end
        local token=next_token(false)
        if not token then return nil,'circuit_state_error',s,d:get('circuit_failures') or 0 end
        return token,nil,s,d:get('circuit_failures') or 0
    end)
end
function M.complete(token,success,relevant)
    if not token then return end
    locked(function()
        local generation=d:get('circuit_generation') or 0
        if token.generation~=generation then return end -- stale completion cannot alter newer state
        local s=current()
        local outcome_sequence=d:get('circuit_outcome_sequence') or 0
        if token.sequence<outcome_sequence and not token.probe then return end
        if s=='HALF_OPEN' then
            if success then
                d:set('circuit_outcome_sequence',token.sequence)
                d:set('circuit_state','CLOSED');d:set('circuit_failures',0);d:set('circuit_probe_count',0)
                ngx.log(ngx.WARN,'inference circuit transition HALF_OPEN -> CLOSED')
            elseif relevant then
                d:set('circuit_outcome_sequence',token.sequence)
                d:set('circuit_generation',generation+1);d:set('circuit_state','OPEN')
                d:set('circuit_until',clock.ms()+cfg('C_CIRCUIT_OPEN_MS',250));d:set('circuit_probe_count',0)
                ngx.log(ngx.WARN,'inference circuit transition HALF_OPEN -> OPEN')
            else d:set('circuit_probe_count',math.max(0,(d:get('circuit_probe_count') or 1)-1)) end
        elseif token.probe and relevant then
            d:set('circuit_outcome_sequence',token.sequence)
            d:set('circuit_generation',generation+1);d:set('circuit_state','OPEN')
            d:set('circuit_until',clock.ms()+cfg('C_CIRCUIT_OPEN_MS',250))
            d:set('circuit_probe_count',0)
            ngx.log(ngx.WARN,'inference circuit transition HALF_OPEN recovery probe -> OPEN')
        elseif s=='CLOSED' then
            if success then d:set('circuit_outcome_sequence',token.sequence);d:set('circuit_failures',0)
            elseif relevant then
                d:set('circuit_outcome_sequence',token.sequence)
                local n=(d:get('circuit_failures') or 0)+1;d:set('circuit_failures',n)
                if n>=cfg('C_CIRCUIT_FAILURE_THRESHOLD',5) then
                    d:set('circuit_generation',generation+1);d:set('circuit_state','OPEN')
                    d:set('circuit_until',clock.ms()+cfg('C_CIRCUIT_OPEN_MS',250))
                    ngx.log(ngx.WARN,'inference circuit transition CLOSED -> OPEN failures=',n)
                end
            end
        end
    end)
end
function M.snapshot() return current(),d:get('circuit_failures') or 0,d:get('pending') or 0 end
return M
