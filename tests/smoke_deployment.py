"""Loopback staging HTTP/WS smoke (Docker compose, or Vite preview + API)."""
import argparse
import asyncio
import json
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import websockets


def run(base, nginx):
    assert urlsplit(base).hostname in ('127.0.0.1','localhost'), 'Only loopback staging is supported'
    def request(path, payload=None, origin=None):
        headers={'Origin':origin or base}
        data=None
        if payload is not None:
            headers['Content-Type']='application/json'; data=json.dumps(payload).encode()
        try:
            with urlopen(Request(base+path,data=data,headers=headers),timeout=20) as r:
                return r.status,r.headers,r.read()
        except HTTPError as e:
            return e.code,e.headers,e.read()
    def get_json(path,payload=None):
        status,_,data=request(path,payload); assert 200<=status<300,(path,status,data[:300]); return json.loads(data)
    status,_,html=request('/'); assert status==200 and b'<html' in html.lower()
    assets=re.findall(rb'(?:src|href)="(/assets/[^\"]+)"',html); assert assets
    for asset in assets: assert request(asset.decode())[0]==200
    policy=get_json('/avatar-policy.json'); assert policy['default']=='builtin' and policy['optional_local_mount']=='/local-avatar/avatar.vrm'
    for path in ['/avatars/default.vrm','/local-avatar/avatar.vrm']:
        status,headers,body=request(path)
        if nginx: assert status==404,(path,status)
        else: assert status==404 or 'text/html' in headers.get('Content-Type',''),(path,status)
        assert not body.startswith(b'glTF')
    if nginx: assert request('/healthz')[0]==200
    assert get_json('/api/health')['schema_version']=='1.0.0'
    plan=get_json('/api/plan',{'text':'Hello! Quantum.', 'fps':15, 'prefer_neural':False})
    assert plan['frames'] and any(t['pose_source']=='fingerspell_placeholder' for c in plan['cues'] for t in c['gloss_tokens'])
    known=get_json('/api/plan',{'text':'Second.', 'fps':15, 'prefer_neural':False})
    assert known['frames'] and any(t['gloss']=='SECOND' and t['pose_source']=='lexicon' for c in known['cues'] for t in c['gloss_tokens']), 'Expected repository preview capture not available'
    async def ws_check():
        ws=base.replace('http://','ws://',1)+'/api/ws/stream'
        async with websockets.connect(ws,origin=base,open_timeout=15) as a:
            await a.send(json.dumps({'text':'synthetic session A','prefer_neural':False,'timestamp_sec':0}))
            ar=json.loads(await a.recv()); token=ar['session_id']; assert ar['pending_text']=='synthetic session A'
            async with websockets.connect(ws,origin=base,open_timeout=15) as b:
                await b.send(json.dumps({'text':'','flush':True,'prefer_neural':False,'timestamp_sec':0}))
                br=json.loads(await b.recv()); assert br['session_id']!=token and not br['emitted']
        result=get_json('/api/stream-chunk',{'session_id':token,'text':'','flush':True,'prefer_neural':False,'timestamp_sec':0})
        assert result['emitted'][0]['source_text']=='synthetic session A'
    asyncio.run(ws_check()); print('Loopback HTTP/assets/plan and same-origin WebSocket isolation/reconnect smoke passed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='http://127.0.0.1:8080');p.add_argument('--require-nginx',action='store_true');a=p.parse_args();run(a.base.rstrip('/'),a.require_nginx)
