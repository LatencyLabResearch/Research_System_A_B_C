// Pure controller logic, separate from request routing and Docker actions.
export function summarize(window, config) {
  const b = Array.isArray(window?.buckets) ? window.buckets : [];
  const samples = b.reduce((n,x)=>n+x.count,0);
  const valid = b.length >= Math.ceil(config.windowSeconds * 0.6)
    && samples >= config.minSamples && b.length >= 2
    && window.now_second - b.at(-1).second <= 2
    && b.every(x=>Number.isFinite(x.mean_ms)&&x.mean_ms>=0&&x.count>0);
  if (!valid) return null;
  const mean = xs=>xs.reduce((s,x)=>s+x.mean_ms,0)/xs.length;
  const half = Math.floor(b.length/2);
  return {mean_ms:mean(b), delta_ms:mean(b.slice(half))-mean(b.slice(0,half)), samples, covered_seconds:b.length};
}
export function decide(config,state,input,now) {
  const {stats,activeCount,enabled,healthy} = input;
  if (!enabled || !stats || !healthy) {
    state.highSince=null; state.lowSince=null;
    return {action:'hold',reason:!enabled?'disabled':!stats?'insufficient_fresh_predictions':'backend_health_guard'};
  }
  // An elevated sustained mean remains a trigger even when the trend plateaus.
  // Falling trend prevents a premature scale-up during recovery.
  const high = stats.mean_ms >= config.upMs && stats.delta_ms >= 0;
  const low = stats.mean_ms <= config.downMs && stats.delta_ms <= 0;
  state.highSince=high?(state.highSince??now):null;
  state.lowSince=low?(state.lowSince??now):null;
  if (now-state.lastChange < config.cooldownMs) return {action:'hold',reason:'cooldown'};
  if (high && now-state.highSince >= config.upHoldMs)
    return activeCount<5?{action:'up',reason:'sustained_high_prediction'}:{action:'hold',reason:'maximum_capacity'};
  if (low && now-state.lowSince >= config.downHoldMs)
    return activeCount>2?{action:'down',reason:'sustained_low_prediction'}:{action:'hold',reason:'minimum_capacity'};
  return {action:'hold',reason:high?'high_persistence':low?'low_persistence':'hysteresis_or_recovery'};
}
