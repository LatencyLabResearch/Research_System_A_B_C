local json=require 'cjson.safe'
if ngx.req.get_method()~='POST' then return ngx.exit(405) end
ngx.req.read_body()
local t=json.decode(ngx.req.get_body_data() or '')
if type(t)~='table' then return ngx.exit(400) end
for id,h in pairs(t) do
    if type(id)~='string' or not id:match('^instance[1-5]$') or type(h)~='table'
       or type(h.healthy)~='boolean' or type(h.observed_at_ms)~='number'
       or (h.healthy and (type(h.ip)~='string' or not h.ip:match('^%d+%.%d+%.%d+%.%d+$'))) then
        return ngx.exit(400)
    end
end
local ok=ngx.shared.autoscaler:safe_set('telemetry',json.encode(t))
if not ok then return ngx.exit(503) end
ngx.say('{"ok":true}')
