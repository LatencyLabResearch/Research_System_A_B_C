-- Executes the actual access phase with mocked OpenResty APIs; no Docker required.
package.path = 'nginx/lua/?.lua;' .. package.path
local values={}
local dict={}
function dict:get(k) return values[k] end
function dict:incr(k,v,init) if values[k]==nil then values[k]=init end; if values[k]==nil then return nil end; values[k]=values[k]+v; return values[k] end
function dict:set(k,v) values[k]=v; return true end
function dict:add(k,v) if values[k]~=nil then return nil,'exists' end;values[k]=v;return true end
function dict:delete(k) values[k]=nil;return true end
local cfg={C_INFERENCE_MODE='synthetic',C_ROUTING_ENABLED='1'}
local oldget=os.getenv; os.getenv=function(k) return cfg[k] or oldget(k) end
local peer={id='instance1',ip='172.18.0.2',port=3001}
local pool={peer,{id='instance2'}}
local available=true
local adaptive_chosen
local state={pool=function() return pool end,telemetry=function() return {} end,signature=function() return 'instance1,instance2' end,
 candidates=function() return available and pool or {} end,reserve=function(c,a) adaptive_chosen=a; return c[1] end,release=function() end}
local value=450;local failure=false;local ticks=0;local recorded=0;local response
package.loaded.state=state
package.loaded.clock={resolution='monotonic_ns',ms=function() ticks=ticks+.01;return ticks end}
package.loaded.features={context=function() return {schema_version=1,request_id='request-1'} end}
package.loaded.rpc={predict=function() if failure then return nil,'timeout' end; return response or {request_id='request-1',source='synthetic',mapping_mode='synthetic',model_id='SYNTHETIC_NOT_ML',predicted_latency_ms=value,inference_ms=0,feature_build_ms=0,server_ms=.01} end}
package.loaded.trend={record=function() recorded=recorded+1 end}
local function run()
  values={};ngx={var={request_id='request-1',c_success='0'},ctx={},shared={routing_state=dict},now=function() return 100 end,exit=function(code) return code end,log=function() end,sleep=function() end}
  return dofile('nginx/lua/access.lua')
end
run();assert(adaptive_chosen and ngx.var.c_policy=='least_inflight' and ngx.var.c_selected=='instance1');assert(recorded==1)
value=100;run();assert(not adaptive_chosen and ngx.var.c_policy=='round_robin')
value=450;cfg.C_ROUTING_ENABLED='0';run();assert(not adaptive_chosen and recorded==3) -- prediction still feeds scaling
cfg.C_ROUTING_ENABLED='1';failure=true;run();assert(not adaptive_chosen and ngx.var.c_policy=='round_robin' and ngx.var.c_reason=='timeout');assert(recorded==3)
failure=false;cfg.C_INFERENCE_MODE='off';run();assert(ngx.var.c_reason=='inference_disabled' and not adaptive_chosen)
available=false;assert(run()==503)
available=true;cfg.C_INFERENCE_MODE='model';cfg.C_ROUTING_ENABLED='0';cfg.C_MODEL_VARIANT='CU'
local cu={request_id='request-1',source='model',mapping_mode='reference_backend_experimental',reference_backend_id='instance1',
 model_variant='CU',model_id='CU__xgboost__T00__100000',artifact_sha256='d15a490add0d39d3489a9f61861e8adec9c8812e8597636314b06d5b250b8',
 feature_count=15,predicted_latency_ms=0,inference_ms=0,feature_build_ms=0,server_ms=.01}
response=cu;run();assert(ngx.var.c_success=='1' and ngx.var.c_prediction=='0' and ngx.var.c_model==cu.model_id)
local cw={request_id='request-1',source='model',mapping_mode='reference_backend_experimental',reference_backend_id='instance1',
 model_variant='CW',model_id='CW__xgboost__T00__400000',artifact_sha256='99531b48308e63bf0082771235365cb740696bec4c8ee00c97ba2c308719b89d',
 feature_count=12,predicted_latency_ms=12.5,inference_ms=.1,feature_build_ms=.2,server_ms=.3}
cfg.C_MODEL_VARIANT='CW';response=cw;run();assert(ngx.var.c_success=='1' and ngx.var.c_model==cw.model_id)
cw.model_id='CU__xgboost__T00__100000';run()
assert(ngx.var.c_success=='0' and ngx.var.c_reason=='model_identity_id_mismatch')
cw.model_id='CW__xgboost__T00__400000';cw.artifact_sha256=cu.artifact_sha256;run()
assert(ngx.var.c_success=='0' and ngx.var.c_reason=='model_identity_checksum_mismatch')
cw.artifact_sha256='99531b48308e63bf0082771235365cb740696bec4c8ee00c97ba2c308719b89d';cw.feature_count=15;run()
assert(ngx.var.c_success=='0' and ngx.var.c_reason=='model_identity_feature_count_mismatch')
cw.feature_count=12;cfg.C_MODEL_VARIANT='CU';run()
assert(ngx.var.c_success=='0' and ngx.var.c_reason=='model_identity_variant_mismatch')
local identity=require 'model_identity'
local valid,why=identity.validate(cu,'CU');assert(valid and why==nil)
valid,why=identity.validate(cw,'CW');assert(valid and why==nil)
local prediction_validation=require 'prediction_validation'
assert(prediction_validation.nonnegative_finite(0))
assert(prediction_validation.nonnegative_finite(12.5))
assert(not prediction_validation.nonnegative_finite(-1))
assert(not prediction_validation.nonnegative_finite(0/0))
assert(not prediction_validation.nonnegative_finite(math.huge))
print('CU/CW identity, zero prediction, mismatch and existing routing assertions passed')
