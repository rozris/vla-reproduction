"""Fetch small provider metadata only. Never resolve or download a weight blob."""
import json
import urllib.request
from urllib.parse import urlencode
from pathlib import Path
import argparse


def fetch(url):
    with urllib.request.urlopen(url,timeout=20) as r:return json.load(r)


def sources():
    prefix="checkpoints/pi05_libero/"
    items=[];page={}
    while True:
        q=urlencode(dict(prefix=prefix,fields="nextPageToken,items(name,size,generation,md5Hash)",**page))
        data=fetch("https://storage.googleapis.com/storage/v1/b/openpi-assets/o?"+q)
        items.extend(data["items"])
        if not data.get("nextPageToken"):break
        page={"pageToken":data["nextPageToken"]}
    repo="nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
    rev=fetch("https://huggingface.co/api/models/"+repo)["sha"]
    hf=fetch(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true")["siblings"]
    candidates=json.loads(Path(__file__).with_name("gr00t-candidates.json").read_text())
    groot=candidates["TJ-chen/GR00T-N1.6-LIBERO-Spatial"]
    return dict(pi05=dict(source="gs://openpi-assets/"+prefix,objects=items,bytes=sum(int(i["size"]) for i in items)),
                cosmos_policy=dict(source="https://huggingface.co/"+repo,revision=rev,files=hf,bytes=sum(i["size"] for i in hf)),
                gr00t_n16=dict(groot,status="awaiting acquisition review"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);a=p.parse_args()
    data=sources()
    with a.out.open("x") as f:json.dump(data,f,indent=2)
