"""Loopback WebSocket, one ordered session per trial. Trace transfer follows the action response."""
import hashlib
import json
from time import perf_counter_ns as now
from threading import Lock
import numpy as np
from tail_spec import K, SUITE, check, digest, publish
from beyond_eval.serving.protocol import encode_request, decode_request, pack, unpack, MAX_BYTES

TIMEOUT = 180


def packet_hash(packet):
    return hashlib.sha256(packet).hexdigest()


def service(ws, model, identity, reset, predict, profile=None):
    init = json.loads(ws.recv(timeout=TIMEOUT))
    check(init["identity"]==identity and type(init["seed"]) is int, "wrong server")
    suite = profile["suite"] if profile else SUITE
    extra = {}
    if profile:
        from tail_audit import trial_seed
        uid = init["uid"]
        check(init["suite"]==suite and init["language"]==profile["tasks"][uid.split("/")[0]]["language"]
              and init["seed"]==trial_seed(profile,uid),"unexpected suite, task or seed")
        extra = dict(suite=suite)
    state = reset(init["seed"])
    ws.send(json.dumps(dict(identity=identity,session=init["session"],initial=state(),**extra)))
    for ordinal,packet in enumerate(ws):
        rid = ordinal-1   # -1,0 warmup; evaluation starts at 1
        obs,meta = decode_request(packet)
        check(type(meta["request_id"]) is int and meta["request_id"]==rid and
              meta["suite"]==suite and meta["task"]==init["language"],"request sequence")
        if rid==1:
            state = reset(init["seed"])
        before = state()
        begin = now()
        inputs, signature, raw, actions = predict(obs,meta["task"])
        end = now()
        check(raw.shape==actions.shape==(K[model],7) and np.isfinite(raw).all()
              and np.isfinite(actions).all(),"policy output")
        response = pack(actions=actions,rid=rid,**extra)
        ws.send(response)
        trace = dict(session=init["session"],rid=rid,language=meta["task"],before=before,after=state(),
                     server_begin=begin,server_end=end,request_sha=packet_hash(packet),
                     response_sha=packet_hash(response),signature=signature,**extra)
        ws.send(pack(raw=raw,canonical=actions,trace=json.dumps(trace),
                     **{"input/"+k:np.asarray(v) for k,v in inputs.items()}))


def listen(ready, model, proof, reset, predict, profile=None):
    from websockets.sync.server import serve
    lock = Lock()
    token = digest(proof)

    def handle(ws):
        with lock:
            service(ws,model,token,reset,predict,profile)

    with serve(handle,"127.0.0.1",0,compression=None,max_size=MAX_BYTES,close_timeout=5) as srv:
        publish(ready,dict(port=srv.socket.getsockname()[1],identity=token,proof=proof))
        srv.serve_forever()


class Client:
    def __init__(self,ws,root,model,init):
        self.ws,self.root,self.model,self.init = ws,root,model,init
        self.suite = init.get("suite",SUITE)
        ws.send(json.dumps(init))
        hello = json.loads(ws.recv(timeout=TIMEOUT))
        check(hello["session"]==init["session"] and hello["identity"]==init["identity"],"session")
        check((hello.get("suite")==self.suite if "suite" in init else hello.get("suite",SUITE)==SUITE),"wrong handshake suite")
        publish(root/"handshake.json",dict(init=init,hello=hello))

    def __call__(self,rid,obs):
        entered = now()
        packet = encode_request(obs,self.init["language"],self.suite,rid)
        send = now()
        self.ws.send(packet)
        response = self.ws.recv(timeout=TIMEOUT)
        received = now()
        parsed = unpack(response)
        check(parsed["rid"].shape==() and parsed["rid"].item()==rid,"response ID mismatch")
        if "suite" in self.init:check(parsed["suite"].item()==self.suite,"wrong response suite")
        actions = parsed["actions"]
        blob = self.ws.recv(timeout=TIMEOUT)
        trace_received = now()
        model = unpack(blob)
        trace = json.loads(model["trace"].item())
        check((trace.get("suite")==self.suite if "suite" in self.init else trace.get("suite",SUITE)==SUITE),"wrong trace suite")
        check(trace["session"]==self.init["session"] and trace["rid"]==rid and
              trace["request_sha"]==packet_hash(packet) and trace["response_sha"]==packet_hash(response)
              and actions.shape==(K[self.model],7) and actions.dtype==model["canonical"].dtype and
              actions.tobytes()==model["canonical"].tobytes(),"response evidence")
        file = self.root/f"wire-{rid}.npz"
        data = pack(request=np.frombuffer(packet,np.uint8),response=np.frombuffer(response,np.uint8),
                    trace_packet=np.frombuffer(blob,np.uint8))
        with file.open("xb") as out:
            out.write(data)
        return dict(rid=rid,send=send,received=received,actions=actions,
                    evidence=dict(observation_sha=packet_hash(packet),entered=entered,trace_received=trace_received,
                                  server_begin=trace["server_begin"],server_end=trace["server_end"],
                                  raw_sha=packet_hash(model["raw"].tobytes()),
                                  canonical_sha=packet_hash(actions.tobytes()),
                                  sha256=packet_hash(data),saved=now()))
