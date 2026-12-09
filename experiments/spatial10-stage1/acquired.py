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
    p.add_argument("model",choices=["cosmos_policy","pi05","gr00t_n16"]);p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path);p.add_argument("manifest",type=Path)
    p.add_argument("--approved-source-sha256",required=True)
    a=p.parse_args()
    check(sha(a.source)==a.approved_source_sha256,"source list differs from acquisition authorization")
    source=read(a.source);info=source[a.model]
    check(not a.manifest.exists(),"manifest already exists")
    if a.model=="gr00t_n16":
        import re
        check(re.fullmatch(r"https://huggingface\.co/[\w.-]+/[\w.-]+",info["source"])
              and re.fullmatch("[a-f0-9]{40}",info["revision"]) and info["finetune_provenance"]
              and info["source_review"]["decision"]=="approved for acquisition" and info["source_review"]["reviewer"].strip(),
              "pinned reviewed source required")
        # Verify the small config objects before fetching any weight.
        import json
        from gr00t_contract import candidate,configuration
        candidate(info)
        from huggingface_hub import hf_hub_download
        repo=info["source"].split("/")[-2:]
        def hub_file(name):
            return Path(hf_hub_download(repo_id="/".join(repo),filename=name,revision=info["revision"]))
        configuration(*(json.loads(hub_file(k).read_text()) for k in ("config.json","processor_config.json")))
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
        if a.model=="gr00t_n16":
            with hub_file(filename).open("rb") as response,target.open("xb") as out:
                shutil.copyfileobj(response,out,1<<20)
            continue
        with urllib.request.urlopen(url,timeout=120) as response, target.open("xb") as out:
            shutil.copyfileobj(response,out,1<<20)
    output(a.manifest,create(a.model,a.destination,source))
