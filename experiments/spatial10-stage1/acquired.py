"""Prepare a new, local pi05 or Cosmos weight directory after source-list approval."""
import argparse
from pathlib import Path
import urllib.parse
import urllib.request
import paths
from inventory import read,sha
from batch import check,output
from manifest import create

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["cosmos_policy","pi05"]);p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path);p.add_argument("manifest",type=Path)
    p.add_argument("--approved-source-sha256",required=True)
    a=p.parse_args()
    check(sha(a.source)==a.approved_source_sha256,"source list differs from acquisition authorization")
    source=read(a.source);info=source[a.model]
    check(not a.manifest.exists(),"manifest already exists")
    if a.model=="pi05":
        files={v["name"].removeprefix("checkpoints/pi05_libero/"):
               "https://storage.googleapis.com/download/storage/v1/b/openpi-assets/o/"+
               urllib.parse.quote(v["name"],safe="")+"?alt=media&generation="+v["generation"]
               for v in info["objects"]}
    else:
        files={v["rfilename"]:info["source"]+"/resolve/"+info["revision"]+"/"+v["rfilename"] for v in info["files"]}
    import shutil
    check(shutil.disk_usage(a.destination.parent).free>info["bytes"],"filesystem capacity")
    check(all(k and not Path(k).is_absolute() and ".." not in Path(k).parts for k in files),"inventory path")
    a.destination.mkdir()
    for filename,url in files.items():
        target=a.destination/filename
        target.parent.mkdir(exist_ok=True,parents=True)
        with urllib.request.urlopen(url,timeout=120) as response, target.open("xb") as out:
            shutil.copyfileobj(response,out,1<<20)
    output(a.manifest,create(a.model,a.destination,source))
