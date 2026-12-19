local json = require 'cjson.safe'
local M = {}
local d = ngx.shared.autoscaler
local r = ngx.shared.routing_state
M.base = {{id='instance1',host='instance1',port=3001},{id='instance2',host='instance2',port=3002}}
function M.pool_json() return d:get('active_pool') or json.encode(M.base) end
function M.pool() return json.decode(M.pool_json()) or M.base end
function M.signature(pool)
    local ids = {}; for _, p in ipairs(pool) do ids[#ids+1] = p.id end
    table.sort(ids); return table.concat(ids, ',')
end
function M.telemetry() return json.decode(d:get('telemetry') or '{}') or {} end
function M.inflight(id) return r:get('inflight:'..id) or 0 end
function M.inflight_json()
    local t={}; for i=1,5 do local id='instance'..i; t[id]=M.inflight(id) end
    return json.encode(t)
end
function M.candidates(pool, tele)
    local result={}; local now=ngx.now()*1000
    local ttl=tonumber(os.getenv('C_HEALTH_TTL_MS')) or 5000
    for _,p in ipairs(pool) do
        local h=tele[p.id]
        if h and h.healthy==true and type(h.ip)=='string' and type(h.observed_at_ms)=='number'
           and now-h.observed_at_ms>=-1000 and now-h.observed_at_ms<=ttl then
            result[#result+1]={id=p.id,port=p.port,ip=h.ip}
        end
    end
    return result
end
function M.reserve(candidates, adaptive)
    if #candidates==0 then return nil end
    -- Shared atomic counter rotates ties across all workers.
    local rr=r:incr('rr',1,0)
    if not rr then return nil end
    local start=(rr-1)%#candidates+1
    local best=candidates[start]
    if adaptive then
        for k=1,#candidates-1 do
            local p=candidates[(start+k-1)%#candidates+1]
            if M.inflight(p.id)<M.inflight(best.id) then best=p end
        end
    end
    local value,err=r:incr('inflight:'..best.id,1,0)
    if not value then ngx.log(ngx.ERR,'reservation failed: ',err); return nil end
    return best
end
function M.release(id)
    local v,err=r:incr('inflight:'..id,-1)
    if not v or v<0 then ngx.log(ngx.ERR,'invalid reservation counter: ',id,' ',err or '') end
end
return M
