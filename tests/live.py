"""Optional transport smoke test. Run python3 tests/live.py target/release/sia with websockets 16."""
import json
import struct
import subprocess
import sys
import time
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

request = dict(open=[True] * 6, ai=False, diagnostics=[False]*2, selected={})


def attach():
    ws = connect(endpoint, origin=origin, proxy=None)
    ws.send(key)
    assert ws.recv(timeout=4) == 'ready'
    ws.send(json.dumps(request))
    assert ws.recv(timeout=5)[0] == 0
    return ws


def sample(ws):
    message = ws.recv(timeout=4)
    if message[0] == 0:
        message = ws.recv(timeout=4)
    assert message[0] == 1
    return struct.unpack_from('<d', message, 1)[0]


with subprocess.Popen([sys.argv[1], '--headless', '--require-key', '--bind', '127.0.0.1', '--port', '0'],
                      stderr=subprocess.PIPE, text=True) as server:
    try:
        origin, key = server.stderr.readline().split()[-1].split('#')
        endpoint = origin.replace('http:', 'ws:') + '/live'
        try:
            connect(endpoint, origin='http://example.invalid', proxy=None)
            raise AssertionError('foreign origin accepted')
        except InvalidStatus as e:
            assert e.response.status_code == 403
        with connect(endpoint, origin=origin, proxy=None) as ws:
            ws.send('incorrect')
            try:
                ws.recv(timeout=3)
                raise AssertionError('invalid key accepted')
            except ConnectionClosed:
                pass
        with attach() as a:
            assert sample(a) == 0
            with attach() as b:
                assert sample(a) == sample(b) > 0
                b.send(json.dumps(dict(request, open=[False]*6)))
                assert sample(a) == sample(b)
            assert sample(a) > 0
        time.sleep(1.3)
        with attach() as c:
            assert sample(c) == 0
        print("PASS origin, key, concurrent viewers, subscription update, disconnect and fresh session")
    finally:
        server.terminate()

with subprocess.Popen([sys.argv[1], '--headless', '--port', '0'],
                      stderr=subprocess.PIPE, text=True) as server:
    try:
        origin = server.stderr.readline().split()[-1]
        assert '#' not in origin
        key = ''
        endpoint = origin.replace('http:', 'ws:') + '/live'
        with attach() as ws:
            assert sample(ws) == 0
            assert sample(ws) > 0
        print("PASS plain URL and live snapshots")
    finally:
        server.terminate()
