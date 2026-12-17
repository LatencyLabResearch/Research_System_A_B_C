"""UDS-only ASGI inference service. Does not train or create a model."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

BUNDLE = Path(os.getenv('C_MODEL_BUNDLE', '/bundle')).resolve()
MODE = os.getenv('C_INFERENCE_MODE', 'off')
FEATURE_MAPPING_MODE = os.getenv('C_FEATURE_MAPPING_MODE', 'disabled')
REFERENCE_BACKEND_ID = os.getenv('C_REFERENCE_BACKEND_ID', 'instance1')
ADAPTER = MODEL = CONTRACT = None
LOAD_ERROR = None


def finite_ms(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError('invalid latency')
    return result


def load_bundle(path):
    contract = json.loads((path / 'contract.json').read_text())
    names = contract['feature_names']
    if (contract['scope'] != 'reference_backend_conditional_request_estimate_experimental'
            or contract.get('feature_mapping_mode') != 'reference_backend_experimental'
            or FEATURE_MAPPING_MODE != contract.get('feature_mapping_mode')
            or contract['unit'] != 'ms'
            or not contract['model_id'] or not contract['target_definition']
            or (contract['prediction_horizon_ms'] is None
                and not contract.get('prediction_horizon_status'))
            or (contract['prediction_horizon_ms'] is not None
                and (type(contract['prediction_horizon_ms']) not in (int, float)
                     or not math.isfinite(contract['prediction_horizon_ms'])
                     or contract['prediction_horizon_ms'] < 0))
            or not isinstance(names, list) or not names
            or not all(isinstance(x, str) and x for x in names)
            or len(names) != len(set(names))):
        raise ValueError('invalid model contract')
    artifact = (path / contract['artifact']).resolve()
    if not artifact.is_relative_to(path.resolve()):
        raise ValueError('artifact outside bundle')
    with artifact.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != contract['artifact_sha256']:
        raise ValueError('artifact checksum mismatch')
    sys.path.insert(0, str(path.resolve()))
    spec = importlib.util.spec_from_file_location('approved_adapter', path / 'adapter.py')
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    model = adapter.load_model(artifact, contract)
    return adapter, model, contract


def initialize():
    global ADAPTER, MODEL, CONTRACT, LOAD_ERROR
    if MODE == 'model':
        if FEATURE_MAPPING_MODE != 'reference_backend_experimental':
            LOAD_ERROR = 'experimental_mapping_disabled'
            print('MODEL_DISABLED', LOAD_ERROR, flush=True)
            return
        try:
            ADAPTER, MODEL, CONTRACT = load_bundle(BUNDLE)
            print('MODEL_READY', CONTRACT['model_id'],
                  'CATEGORICAL_VOCABULARY',
                  json.dumps(CONTRACT['_categorical_vocabulary'], sort_keys=True), flush=True)
        except Exception as exc:
            LOAD_ERROR = type(exc).__name__
            print('MODEL_UNAVAILABLE', repr(exc), flush=True)


def prediction(context):
    if not isinstance(context, dict) or context.get('schema_version') != 1:
        raise ValueError('invalid observation context')
    start = time.perf_counter_ns()
    if MODE == 'synthetic':
        value = finite_ms(os.getenv('C_SYNTHETIC_MS', '450'))
        return dict(predicted_latency_ms=value, source='synthetic', model_id='SYNTHETIC_NOT_ML',
                    feature_build_ms=0.0, inference_ms=0.0,
                    mapping_mode='synthetic', reference_backend_id='')
    if MODE != 'model' or ADAPTER is None:
        raise RuntimeError('model unavailable')
    features = ADAPTER.build_features(context, CONTRACT)
    if not isinstance(features, dict) or set(features) != set(CONTRACT['feature_names']):
        raise ValueError('feature contract mismatch')
    ordered = {name: features[name] for name in CONTRACT['feature_names']}
    built = time.perf_counter_ns()
    # Adapter owns the exact preprocessing and target interpretation.
    result = ADAPTER.predict_ms(MODEL, ordered, CONTRACT)
    value = finite_ms(result)
    end = time.perf_counter_ns()
    return dict(predicted_latency_ms=value, source='model', model_id=CONTRACT['model_id'],
                feature_build_ms=(built-start)/1e6, inference_ms=(end-built)/1e6,
                mapping_mode=CONTRACT['feature_mapping_mode'],
                reference_backend_id=REFERENCE_BACKEND_ID)


async def app(scope, receive, send):
    if scope['type'] == 'lifespan':
        while True:
            message = await receive()
            if message['type'] == 'lifespan.startup':
                initialize()
                await send({'type':'lifespan.startup.complete'})
            elif message['type'] == 'lifespan.shutdown':
                await send({'type':'lifespan.shutdown.complete'})
                return
    if scope['type'] != 'http':
        return
    start = time.perf_counter_ns()
    status = 200
    if scope['path'] == '/health' and scope['method'] == 'GET':
        ready = MODE == 'synthetic' or (MODE == 'model' and ADAPTER is not None)
        status = 200 if ready else 503
        result = {'ready':ready, 'mode':MODE, 'feature_mapping_mode':FEATURE_MAPPING_MODE,
                  'reference_backend_id':REFERENCE_BACKEND_ID, 'error':LOAD_ERROR}
    elif scope['path'] != '/predict' or scope['method'] != 'POST':
        status, result = 404, {'error':'not_found'}
    else:
        try:
            data = bytearray()
            while True:
                message = await receive()
                if message['type'] == 'http.disconnect':
                    return
                data.extend(message.get('body', b''))
                if len(data) > 32768:
                    raise ValueError('request too large')
                if not message.get('more_body', False):
                    break
            result = prediction(json.loads(data))
        except RuntimeError:
            status, result = 503, {'error':'model_unavailable'}
        except (ValueError, KeyError, TypeError):
            status, result = 422, {'error':'invalid_or_unavailable_features'}
        except Exception:
            status, result = 500, {'error':'inference_failure'}
    # Server application time, excluding response serialization and socket write.
    result['server_ms'] = (time.perf_counter_ns()-start)/1e6
    body = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()
    await send({'type':'http.response.start','status':status,
                'headers':[(b'content-type',b'application/json'),(b'content-length',str(len(body)).encode())]})
    await send({'type':'http.response.body','body':body})
