local json=require 'cjson.safe'
if ngx.req.get_method()~='POST' then return ngx.exit(405) end
ngx.req.read_body()
local body=json.decode(ngx.req.get_body_data() or '')
local pool=body and body.pool
if type(pool)~='table' or #pool<2 or #pool>5 then return ngx.exit(400) end
local seen={}
for _,p in ipairs(pool) do
    if type(p)~='table' or type(p.id)~='string' then return ngx.exit(400) end
    local n=tonumber(p.id:match('^instance([1-5])$'))
    if not n or seen[p.id] or p.host~=p.id or p.port~=3000+n then return ngx.exit(400) end
    seen[p.id]=true
end
if not seen.instance1 or not seen.instance2 then return ngx.exit(400) end
local ok,err=ngx.shared.autoscaler:safe_set('active_pool',json.encode(pool))
if not ok then ngx.log(ngx.ERR,err); return ngx.exit(503) end
ngx.say('{"ok":true}')
