local state=require 'state'
local seconds=tonumber(ngx.var.arg_seconds) or 10
if seconds<2 or seconds>55 or seconds%1~=0 then return ngx.exit(400) end
local source=ngx.var.arg_source
if source~='model' and source~='synthetic' then return ngx.exit(400) end
ngx.say(require('cjson.safe').encode(require('trend').read(state.signature(state.pool()),source,seconds)))
