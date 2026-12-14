-- A minimal bounded HTTP/1.1 client for the private UDS endpoint.
-- ASGI sidecar always returns small Content-Length JSON bodies; no chunked responses.
local json=require 'cjson.safe'
local clock=require 'clock'
local M={}
function M.predict(context)
    local body,err=json.encode(context)
    if not body then return nil,err end
    local sock=ngx.socket.tcp()
    local budget=tonumber(os.getenv('C_RPC_TIMEOUT_MS')) or 5
    local deadline=clock.ms()+budget
    local function timeout()
        local remaining=deadline-clock.ms()
        if remaining<=0 then return false end
        sock:settimeout(math.max(1,math.ceil(remaining))); return true
    end
    local function fail(reason) sock:close(); return nil,reason end
    if not timeout() then return fail('deadline') end
    local ok; ok,err=sock:connect('unix:/run/ml/predict.sock')
    if not ok then return fail('connect:'..tostring(err)) end
    if not timeout() then return fail('deadline') end
    ok,err=sock:send('POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: '..#body..'\r\n\r\n'..body)
    if not ok then return fail('send:'..tostring(err)) end
    if not timeout() then return fail('deadline') end
    local line; line,err=sock:receive('*l')
    if not line then return fail('status:'..tostring(err)) end
    local status=tonumber(line:match('^HTTP/1%.[01] (%d%d%d)'))
    local length,close,chunked
    for _=1,24 do
        if not timeout() then return fail('deadline') end
        line,err=sock:receive('*l'); if not line then return fail('header:'..tostring(err)) end
        if line=='' then break end
        local key,value=line:match('^([^:]+):%s*(.*)$')
        if not key then return fail('bad_header') end
        key=key:lower()
        if key=='content-length' then length=tonumber(value) end
        if key=='connection' and value:lower()=='close' then close=true end
        if key=='transfer-encoding' then chunked=true end
    end
    if line~='' or chunked or not length or length<1 or length>16384 or length%1~=0 then return fail('bad_length') end
    if not timeout() then return fail('deadline') end
    local payload; payload,err=sock:receive(length)
    if not payload then return fail('body:'..tostring(err)) end
    if close then sock:close() else sock:setkeepalive(30000,32) end
    if clock.ms()>deadline then return nil,'deadline' end
    if status~=200 then return nil,'http_'..tostring(status) end
    local response=json.decode(payload)
    if type(response)~='table' then return nil,'invalid_json' end
    return response
end
return M
