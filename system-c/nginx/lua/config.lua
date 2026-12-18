local M={}
local function number(name,default,min,max,integer)
    local raw=os.getenv(name);local value=tonumber(raw or default)
    if not value or value<min or value>max or (integer and value%1~=0) then
        error(name..' is outside its supported range')
    end
    return value
end
function M.validate()
    local mode=os.getenv('C_INFERENCE_MODE') or 'off'
    local variant=os.getenv('C_MODEL_VARIANT') or 'CU'
    local mapping=os.getenv('C_FEATURE_MAPPING_MODE') or 'disabled'
    local routing=os.getenv('C_ROUTING_ENABLED') or '0'
    local scaling=os.getenv('C_SCALING_ENABLED') or '0'
    if mode~='off' and mode~='model' and mode~='synthetic' then error('unsupported C_INFERENCE_MODE') end
    if variant~='CU' and variant~='CW' then error('C_MODEL_VARIANT must be CU or CW') end
    if mapping~='disabled' and mapping~='reference_backend_experimental' and mapping~='synthetic' then error('unsupported C_FEATURE_MAPPING_MODE') end
    if (routing~='0' and routing~='1') or (scaling~='0' and scaling~='1') then error('routing/scaling flags must be 0 or 1') end
    if mode=='model' and mapping~='reference_backend_experimental' then error('model inference requires experimental reference mapping') end
    if mode=='off' and mapping~='disabled' then error('inference-off mode requires disabled feature mapping') end
    if mode=='synthetic' and mapping~='disabled' and mapping~='synthetic' then error('synthetic inference has incompatible feature mapping') end
    if mode=='off' and (routing=='1' or scaling=='1') then error('routing/scaling interventions require inference enabled') end
    if mode=='model' and not (os.getenv('C_REFERENCE_BACKEND_ID') or 'instance1'):match('^instance[1-5]$') then error('invalid C_REFERENCE_BACKEND_ID') end
    number('C_RPC_TIMEOUT_MS',50,1,10000,true)
    number('C_MAX_PENDING',32,1,100000,true)
    number('C_ROUTING_THRESHOLD_MS',300,0,10000000,false)
    number('C_HEALTH_TTL_MS',5000,1,3600000,true)
    number('C_CIRCUIT_FAILURE_THRESHOLD',5,1,1000,true)
    number('C_CIRCUIT_OPEN_MS',250,1,60000,true)
    number('C_CIRCUIT_HALF_OPEN_MAX_PROBES',1,1,16,true)
end
return M
