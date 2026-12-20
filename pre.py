import os
import time
import json
from pathlib import Path
from link import Link, sha
import torch
from overnight.smoke_test import CASES, run
from overnight.wave2 import LRU

def gpu():
    assert os.environ["NVIDIA_TF32_OVERRIDE"]==os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]=="0"
    assert os.environ["test_access"]=="false"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert torch.cuda.device_count()==1
    p=torch.cuda.get_device_properties(0)
    assert "H200" in p.name and p.total_memory > 130*2**30
    return dict(device=p.name,mib=p.total_memory//2**20,torch=str(torch.__version__),cuda=torch.version.cuda,tf32=False,test_access=False)

def smoke(d):
    times={}
    for m in ("LRU","CNN1D","TCN","iTransformer","LSTM"):
        times[m]={c:round(run(m,c,d,1,False,False),2) for c in CASES}
    layer=LRU(32,16,0.99).to(d)
    x=torch.randn(2,129,32,device=d)
    valid=torch.arange(129,device=d)[None,:]<torch.tensor([[129],[117]],device=d)
    y=layer(x,valid,prefix_valid=True)
    ref=layer(x,valid,initial=torch.zeros(2,16,dtype=torch.complex64,device=d))
    torch.testing.assert_close(y,ref,atol=3e-5,rtol=3e-5)
    return times,layer,(y-ref).abs().max().item()

if __name__=="__main__":
    info=gpu()
    print(info,flush=True)
    link=Link("pre")
    assert not link.event(phase="pre",**info)
    out=Path("/app/output/results/overnight_v1/pre")
    out.mkdir(parents=True,exist_ok=True)
    digest=link.request("probe_sha").decode()
    start=time.monotonic()
    data=link.request("probe")
    seconds=time.monotonic()-start
    assert len(data)==16*2**20 and sha(data)==digest
    import tempfile
    import zlib
    os.environ["LIMIT"] = "36000"
    import main

    packed = zlib.compress(data, 1)
    class Probe:
        def request(self, path):
            pos = int(path.split("/")[-1])
            return packed[pos:pos + 8*2**20]
    main.PLAN = {"inputs": {"0": {"task":"probe", "path":"probe.bin",
        "sha":sha(packed), "raw_sha":digest, "size":len(packed)}}}
    with tempfile.TemporaryDirectory() as tmp:
        assert main.stage("probe", Path(tmp), Probe()) == len(packed)
    assert __import__("shutil").disk_usage("/tmp").free > 16*2**30
    torch.cuda.set_per_process_memory_fraction(21 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    times,layer,err=smoke(torch.device("cuda"))
    ck=out/"probe.pt"
    torch.save(layer.state_dict(),ck)
    layer.load_state_dict(torch.load(ck,weights_only=True),strict=True)
    cksha=link.put(ck,"probe.pt")
    assert link.request("stop_probe")==b"stop"
    j=out/"probe.json"
    report=dict(**info,smoke_ms=times,fft_error=err,probe_sha=digest,ck_sha=cksha,stop_probe=True,MB_s=len(data)/1e6/seconds,seconds=seconds,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    j.write_text(json.dumps(report))
    js=link.put(j,"probe.json")
    assert not link.event(phase="preflight_pass",json_sha=js,**report)
