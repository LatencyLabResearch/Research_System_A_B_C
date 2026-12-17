local state=require 'state'
local clock=require 'clock'
local start=clock.ms()
local pool,tele=state.pool(),state.telemetry()
local mode=os.getenv('C_INFERENCE_MODE') or 'off'
local context=require('features').context(pool,tele,state)
local route_enabled=os.getenv('C_ROUTING_ENABLED')=='1'
local d=ngx.shared.routing_state
local function finite(n) return type(n)=='number' and n==n and n>=0 and n<math.huge end
local prediction,reason
ngx.var.c_clock=clock.resolution
ngx.var.c_run=os.getenv('C_RUN_ID') or 'dev'
ngx.var.c_arrival=tostring(ngx.now()*1000)
if context then
    ngx.var.c_log='1'; ngx.var.c_pred_pool=tostring(#pool)
    if mode~='model' and mode~='synthetic' then reason='inference_off'
    elseif d:get('circuit_open') then reason='circuit_open'
    else
        local pending=d:incr('pending',1,0)
        if not pending then reason='pending_counter_error'
        elseif pending>(tonumber(os.getenv('C_MAX_PENDING')) or 32) then
            d:incr('pending',-1); reason='inference_overloaded'
        else
            -- Keep the reservation in request context in case the client aborts during RPC.
            ngx.ctx.pending=true
            local begin=clock.ms()
            local ok,res,err=pcall(require('rpc').predict,context)
            local elapsed=clock.ms()-begin
            d:incr('pending',-1); ngx.ctx.pending=false
            ngx.var.c_rpc=string.format('%.6f',elapsed)
            local mapping_valid = res and (
                (mode=='model' and res.mapping_mode=='reference_backend_experimental'
                    and type(res.reference_backend_id)=='string'
                    and res.reference_backend_id:match('^instance[1-5]$'))
                or (mode=='synthetic' and res.mapping_mode=='synthetic'))
            if ok and res and res.source==mode and mapping_valid and finite(res.predicted_latency_ms) and finite(res.inference_ms)
                and finite(res.feature_build_ms) and finite(res.server_ms) and type(res.model_id)=='string' then
                prediction=res.predicted_latency_ms
                ngx.var.c_pred_at=tostring(ngx.now()*1000)
                ngx.var.c_prediction=tostring(prediction); ngx.var.c_source=res.source; ngx.var.c_model=res.model_id
                ngx.var.c_mapping=res.mapping_mode; ngx.var.c_reference=res.reference_backend_id or ''
                ngx.var.c_inference=tostring(res.inference_ms); ngx.var.c_features=tostring(res.feature_build_ms)
                ngx.var.c_server=tostring(res.server_ms)
                ngx.var.c_residual=string.format('%.6f',elapsed-res.server_ms)
                require('trend').record(state.signature(pool),mode,prediction)
                reason=route_enabled and 'prediction_ok' or 'routing_disabled'
            else
                reason=ok and (err or 'invalid_prediction') or 'rpc_exception'
                d:set('circuit_open',true,1)
            end
        end
    end
else reason='not_experimental_endpoint' end
-- Re-read state after the yielding inference call. If capacity changed, the
-- prediction describes the old pool; don't apply it to the new routing state.
local old_sig=state.signature(pool)
pool,tele=state.pool(),state.telemetry()
if prediction and old_sig~=state.signature(pool) then prediction=nil; reason='pool_changed_during_inference' end
local threshold=tonumber(os.getenv('C_ROUTING_THRESHOLD_MS')) or 300
local adaptive=route_enabled and prediction~=nil and prediction>=threshold
ngx.var.instance_count=tostring(#pool)
ngx.var.c_policy=adaptive and 'least_inflight' or 'round_robin'
ngx.var.c_reason=reason or 'unknown'
local peer=state.reserve(state.candidates(pool,tele),adaptive)
if not peer then
    ngx.var.c_reason='no_healthy_backend:'..ngx.var.c_reason
    ngx.var.c_overhead=string.format('%.6f',clock.ms()-start)
    return ngx.exit(503)
end
ngx.ctx.peer=peer
ngx.var.c_selected=peer.id
ngx.var.c_overhead=string.format('%.6f',clock.ms()-start)
