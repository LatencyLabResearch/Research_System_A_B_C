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
local value=450;local failure=false;local ticks=0;local recorded=0
package.loaded.state=state
package.loaded.clock={resolution='monotonic_ns',ms=function() ticks=ticks+.01;return ticks end}
package.loaded.features={context=function() return {schema_version=1,request_id='request-1'} end}
package.loaded.rpc={predict=function() if failure then return nil,'timeout' end; return {request_id='request-1',source='synthetic',mapping_mode='synthetic',model_id='SYNTHETIC_NOT_ML',predicted_latency_ms=value,inference_ms=0,feature_build_ms=0,server_ms=.01} end}
package.loaded.trend={record=function() recorded=recorded+1 end}
local function run()
  values={};ngx={var={request_id='request-1'},ctx={},shared={routing_state=dict},now=function() return 100 end,exit=function(code) return code end,log=function() end,sleep=function() end}
  return dofile('nginx/lua/access.lua')
end
run();assert(adaptive_chosen and ngx.var.c_policy=='least_inflight' and ngx.var.c_selected=='instance1');assert(recorded==1)
value=100;run();assert(not adaptive_chosen and ngx.var.c_policy=='round_robin')
value=450;cfg.C_ROUTING_ENABLED='0';run();assert(not adaptive_chosen and recorded==3) -- prediction still feeds scaling
cfg.C_ROUTING_ENABLED='1';failure=true;run();assert(not adaptive_chosen and ngx.var.c_policy=='round_robin' and ngx.var.c_reason=='timeout');assert(recorded==3)
failure=false;cfg.C_INFERENCE_MODE='off';run();assert(ngx.var.c_reason=='inference_disabled' and not adaptive_chosen)
available=false;assert(run()==503)
print('6 mocked routing assertions passed')
