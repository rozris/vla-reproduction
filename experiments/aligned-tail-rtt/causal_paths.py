"""Locate original study, GO pilot and approved GO assets, without starting jobs."""
import argparse
import sys
from pathlib import Path

from source_audit import GO as GO_REV, SPATIAL
from tail_spec import GO_PLAN, K, SCHEMA, check, read, sha, trials


def study_at(root):
    for m in K:
        sync = root/m/"sync"
        path = sync/"plan.json"
        plan = read(path)
        profile = plan["profile"]
        check(plan["schema"] == SCHEMA and plan["scope"] == "study"
              and plan["trials"] == trials("study") and plan["condition"]["mode"] == "sync"
              and profile["revision"] == SPATIAL and profile["suite"] == "libero_spatial"
              and profile["model"] == m, "not a Spatial v3 study")
        cal = read(root/m/"calibration.json")
        check(cal["source"] == str(sync) and cal["source_sha"] == sha(path)
              and cal["scope"] == "study", "foreign or changed sync calibration")
    return root


def pilot_at(root):
    from go_sweep import check_header
    profiles = check_header(root, "pilot")
    check(all(p["revision"] == GO_REV for p in profiles.values()), "not the GO pilot revision")
    return root


def assets_at(path, pilot):
    # Only metadata discovery. object_diag --check-assets revalidates models & runtimes.
    pr = read(pilot/"sweep.json")["profiles"]
    ledger = read(path)
    check(ledger["schema"] == GO_PLAN.schema + ".assets"
          and isinstance(ledger["approved_by"], str) and ledger["approved_by"].strip()
          and ledger["groups"].keys() == GO_PLAN.groups.keys(), "unapproved or foreign GO ledger")
    pin = sha(path)
    for key, entry in ledger["groups"].items():
        p = pr[key]
        check(p["assets_sha"] == pin and p["profile_file"] == entry["profile"]
              and p["profile_sha"] == entry["profile_sha"] == sha(entry["profile"])
              and (entry["suite"], entry["model"]) == GO_PLAN.groups[key],
              "GO ledger or profile drift: " + key)
    return path


def unique(label, candidates, verify):
    errors = []
    matches = []
    for path in sorted({p.resolve() for p in candidates}):
        try:
            matches.append(verify(path))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
    if len(matches) != 1:
        details = [str(p) for p in matches] + errors
        raise ValueError(f"{label}: {len(matches)} matches; specify --{label} explicitly. "
                         + "; ".join(details))
    return matches[0]


def resolve(a):
    if a.item == "study":
        paths = [a.study] if a.study else a.runs.glob("aligned-tail-ab-*/study")
        return unique("study", paths, study_at)
    paths = [a.go] if a.go else a.runs.glob("go-b-*/pilot")
    pilot = unique("go", paths, pilot_at)
    if a.item == "go":
        return pilot
    paths = [a.assets] if a.assets else [pilot.parent/"assets.json"]
    return unique("assets", paths, lambda p: assets_at(p, pilot))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("item", choices=("study", "go", "assets"))
    p.add_argument("--runs", type=Path, default=Path.home()/"vla-reproduction"/"h100-runs")
    for option in ("study", "go", "assets"):
        p.add_argument("--" + option, type=Path)
    try:
        print(resolve(p.parse_args()))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
