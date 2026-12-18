package.path='nginx/lua/?.lua;'..package.path
local values={}
local dict={}
function dict:get(k) return values[k] end
function dict:set(k,v,ttl) values[k]=v;return true end
function dict:delete(k) values[k]=nil;return true end
function dict:add(k,v,ttl) if values[k]~=nil then return nil,'exists' end;values[k]=v;return true end
function dict:incr(k,delta,init) if values[k]==nil then values[k]=init end;if values[k]==nil then return nil end;values[k]=values[k]+delta;return values[k] end
ngx={shared={routing_state=dict},ERR=3,WARN=4,log=function() end,
    now=function() return now end,sleep=function() now=now+.001 end}
local env={C_CIRCUIT_FAILURE_THRESHOLD='4',C_CIRCUIT_OPEN_MS='250',C_CIRCUIT_HALF_OPEN_MAX_PROBES='1'}
local oldget=os.getenv;os.getenv=function(k) return env[k] or oldget(k) end
now=10
package.loaded.clock={ms=function() return now*1000 end}
local circuit=require 'circuit'
local token=assert(circuit.admit());circuit.complete(token,false,true)
local state,failures=circuit.snapshot();assert(state=='CLOSED' and failures==1,'isolated failure stays closed')
local old=assert(circuit.admit());local newer=assert(circuit.admit())
circuit.complete(newer,false,true)
circuit.complete(old,true,false)
state,failures=circuit.snapshot();assert(state=='CLOSED' and failures==2,'older success cannot erase newer failure')
token=assert(circuit.admit());circuit.complete(token,false,true)
state,failures=circuit.snapshot();assert(state=='CLOSED' and failures==3,'still closed below configured threshold')
token=assert(circuit.admit());circuit.complete(token,false,true)
state,failures=circuit.snapshot();assert(state=='OPEN' and failures==4,'threshold opens breaker')
local denied,reason=circuit.admit();assert(not denied and reason=='circuit_open','open bypasses inference')
now=now+.251
local probe=assert(circuit.admit());state=circuit.snapshot();assert(state=='HALF_OPEN','cooldown enters half-open')
denied,reason=circuit.admit();assert(not denied and reason=='circuit_probe_busy','only one probe admitted')
circuit.complete(probe,true,false)
state,failures=circuit.snapshot();assert(state=='CLOSED' and failures==0,'successful probe closes circuit')
token=assert(circuit.admit());circuit.complete(token,false,true)
token=assert(circuit.admit());circuit.complete(token,false,true)
token=assert(circuit.admit());circuit.complete(token,false,true)
token=assert(circuit.admit());circuit.complete(token,false,true)
now=now+.251;probe=assert(circuit.admit());circuit.complete(probe,false,true)
state=circuit.snapshot();assert(state=='OPEN','failed recovery reopens circuit')
now=now+.251;probe=assert(circuit.admit());circuit.complete(probe,false,false)
state=circuit.snapshot();assert(state=='HALF_OPEN','request feature failure does not reopen service circuit')
print('circuit breaker state assertions passed')
