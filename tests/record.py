"""No GPU, real model, browser or third-party Python packages required."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


long_prompt = os.getenv("SIA_TEST_LONG") == "1"
tokens = 8192 if long_prompt else 40
seconds = 2 if long_prompt else .125


class Router(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/models':
            data = dict(data=[dict(id='Qwen3.5-4B-Q4_K_M', context_length=65536,
                                   status=dict(value='loaded', args=['/test/b13604/llama-server', '--port', '1234']))])
        elif self.path.startswith('/slots?'):
            i = self.server.count
            self.server.count += 1
            # Exercise the former 450 ms timeout during a multi-batch prefill.
            if long_prompt and i == 2:
                time.sleep(.65)
            processed = min(tokens,4096*i) if long_prompt else tokens
            decoded = (60 if i == 3 else 0) if long_prompt else (20*i if i < 4 else 0)
            data = [dict(is_processing=1 <= i <= 3, n_ctx=65536, id_task=2,
                         n_prompt_tokens_cache=2, n_prompt_tokens=tokens+2, n_prompt_tokens_processed=processed,
                         next_token=[dict(n_decoded=decoded)],
                         finish_reason='cancelled' if i == 4 else '')]
        elif self.path.startswith('/metrics?'):
            done = self.server.count >= 5
            values = [tokens, seconds, 60, 2.5] if done else [0]*4
            keys = ['prompt_tokens_total','prompt_seconds_total','tokens_predicted_total','tokens_predicted_seconds_total']
            self.send_response(200)
            self.end_headers()
            self.wfile.write(''.join(f'llamacpp:{k} {v}\n' for k,v in zip(keys,values)).encode())
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


with tempfile.TemporaryDirectory() as home, HTTPServer(('127.0.0.1', 0), Router) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    path = Path(home)/'sia/model-stats.csv'
    env = dict(os.environ, HOME=home, SIA_LLAMA_METRICS="0", SIA_LLAMA_PORT=str(server.server_port))
    for n in (1, 2, 3):
        server.count = 0
        binary = sys.argv[2] if n == 1 and len(sys.argv)>2 else sys.argv[1]
        with subprocess.Popen([binary, '--headless','--bind','127.0.0.1', '--port', '0', '--record'],
                              env=env) as proc:
            try:
                for _ in range(95):
                    time.sleep(.1)
                    if server.count >= 6:
                        time.sleep(.35)
                        break
                with path.open() as f:
                    if n==1 and len(sys.argv)>2:
                        if not f.readline().startswith('SIA Benchmark,'):
                            f.seek(0)
                    else:
                        assert f.readline().startswith("SIA Benchmark,0.2,Minimum compatible,0.2,SIA version,")
                    rows = list(csv.DictReader(f))
                # Old files may lack hardware metadata, yielding a separate key.
                assert len(rows) in ((1, 2) if n > 1 and len(sys.argv)>2 else (1,))
                assert sum(int(x['Requests']) for x in rows) == n
                expected = n - (len(rows)-1)
                row = rows[-1]
                assert row['Model'].strip() == 'Qwen3.5-4B'
                assert int(row['Requests']) == int(row['Cancelled']) == expected
                assert float(row['Output tokens']) == 60
                assert float(row['Failure %']) == 100
                if binary != sys.argv[1]:
                    original = path.read_bytes()
                else:
                    if len(sys.argv)>2:
                        assert any(b.read_bytes()==original for b in path.parent.glob('*.bak'))
                    assert list(row)[:5] == ['Identifier','Out tok/s','In tok/s','Fail %','kWh/Mtok']
                    assert list(row)[5:10]==['Context','KV K','KV V','Flash','GPU weights %']
                    assert row['Context']=='65536'
                    assert row['Fail %'] == '100'
                    assert row['Runs'] == str(expected)
                    assert row['Identifier'] == 'Qwen3.5-4B-Q4_K_M'
                    assert row['Output tokens'] == '60.00000'
                    if not row['GPU W'].strip():
                        assert row['kWh/Mtok'] == ''
                    assert len(row['Config hash'])==32
                    assert row['Contributor hash']==''
                    assert float(row['Prompt ms'])==1000*seconds
                    assert float(row['In tok/s'])==tokens/seconds
                    assert float(row['Peak context'])==tokens+2
                    assert abs(float(row['Cache reuse %'])-100*2/(tokens+2))<.001
                    assert None not in row
                assert row['Checksum'] != '!'
                print('PASS headless recording', n)
            finally:
                proc.terminate()
