import importlib.util, json, os, pathlib, socket, subprocess, sys, tempfile, time, unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]

@unittest.skipUnless(importlib.util.find_spec('uvicorn') and importlib.util.find_spec('h11'),
                     'UDS integration tests require the pinned inference runtime dependencies')
class UdsTests(unittest.TestCase):
    def check_mode(self,mode,expected):
        with tempfile.TemporaryDirectory() as tmp:
            sock=pathlib.Path(tmp)/'p.sock'
            env={**os.environ,'C_INFERENCE_MODE':mode,'C_SYNTHETIC_MS':'450'}
            proc=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--uds',str(sock),'--http','h11','--no-access-log'],cwd=ROOT/'inference',env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                for _ in range(100):
                    if sock.exists(): break
                    if proc.poll() is not None: self.fail('sidecar exited')
                    time.sleep(.03)
                self.assertTrue(sock.exists())
                # Real HTTP over Unix socket, no model training.
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
                    client.settimeout(3);client.connect(str(sock))
                    reader=client.makefile('rb')
                    payload=json.dumps({'schema_version':1}).encode()
                    for _ in range(2):
                        client.sendall(b'POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: '+str(len(payload)).encode()+b'\r\n\r\n'+payload)
                        code=int(reader.readline().split()[1]);self.assertEqual(code,expected)
                        headers={}
                        while True:
                            line=reader.readline().strip()
                            if not line: break
                            k,v=line.split(b':',1);headers[k.lower()]=v.strip()
                        body=json.loads(reader.read(int(headers[b'content-length'])))
                        if mode=='synthetic':
                            self.assertEqual(body['source'],'synthetic');self.assertEqual(body['predicted_latency_ms'],450)
                            self.assertEqual(body['model_id'],'SYNTHETIC_NOT_ML');self.assertGreaterEqual(body['server_ms'],0)
                        else: self.assertEqual(body['error'],'model_unavailable')
                    reader.close()
            finally:
                proc.terminate();proc.wait(timeout=5)
    def test_synthetic_uds_keepalive(self): self.check_mode('synthetic',200)
    def test_missing_model_uds(self): self.check_mode('model',503)
    def test_off_uds(self): self.check_mode('off',503)

if __name__=='__main__': unittest.main()
