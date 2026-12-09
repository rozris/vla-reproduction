"""Hash a locally provisioned, reviewed snapshot after comparing the provider's file listing."""
import argparse
import base64
import hashlib
from pathlib import Path
from batch import output,check
from inventory import sha,read

def create(model,root,source):
    info=source[model]
    files={str(p.relative_to(root)):p for p in root.rglob("*") if p.is_file()}
    if model=="pi05":
        expected={r["name"].split("checkpoints/pi05_libero/",1)[1]:r for r in info["objects"]}
    else:expected={r["rfilename"]:r for r in info["files"]}
    check(set(expected)==set(files),"provider file inventory differs")
    pins={}
    for name,path in files.items():
        row=expected[name]
        check(int(row["size"])==path.stat().st_size,"size "+name)
        pin=sha(path)
        if row.get("md5Hash"):
            h=hashlib.md5()
            with path.open("rb") as f:
                for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
            check(base64.b64encode(h.digest()).decode()==row["md5Hash"],name)
        if "lfs" in row:check(row["lfs"]["sha256"]==pin,name)
        if model!="pi05" and "lfs" not in row:
            check(hashlib.sha1(f"blob {path.stat().st_size}\0".encode()+path.read_bytes()).hexdigest()==row["blobId"],name)
        pins[name]=dict(bytes=path.stat().st_size,sha256=pin)
    revision=info.get("revision") or {k:r["generation"] for k,r in expected.items()}
    extra={}
    if model=="gr00t_n16":
        from gr00t_contract import candidate,configuration
        candidate(info)
        configuration(read(root/"config.json"),read(root/"processor_config.json"))
        check(info["finetune_provenance"] and info["source_review"]["reviewer"].strip() and
              info["source_review"]["decision"]=="approved for acquisition","source review missing")
        extra=dict(license=info["license"],release="N1.6",embodiment="LIBERO_PANDA",finetune_provenance=info["finetune_provenance"])
    return dict(**extra,source=info["source"],model=model,revision=revision,reviewed_finetune=True,files=pins)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["pi05","cosmos_policy","gr00t_n16"]);p.add_argument("weights",type=Path)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    output(a.out,create(a.model,a.weights,read(a.source)))
