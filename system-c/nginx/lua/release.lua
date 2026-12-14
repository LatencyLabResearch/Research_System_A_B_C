if ngx.ctx.pending then ngx.shared.routing_state:incr('pending',-1); ngx.ctx.pending=false end
if ngx.ctx.peer then require('state').release(ngx.ctx.peer.id); ngx.ctx.peer=nil end
