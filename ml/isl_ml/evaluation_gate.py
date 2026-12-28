"""Optional strict commercial held-out evaluation preflight (no training or data writes).

Requires trusted externally reviewed source metadata and a private consent ledger.
A pass verifies consistency, not truth of identities, legal rights, or sign accuracy.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit
from typing import Mapping
from .provenance import validate_manifest

VERSION = "heldout_preflight_v1"
SPLITS = ("train","validation","test")
SCOPE = "ml_training_and_evaluation"
REQUIRED = ("id","gloss","source_dataset","source_url","attribution","license","source_clip_id",
            "source_video_path","source_sha256","signer_id","signer_group_id","consent_version",
            "official_split","recording_group_id","reviewed_content_group_id","review_evidence_id",
            "pose_path","pose_sha256","preview_path","preview_sha256")
HASHES = ("source_sha256","pose_sha256","preview_sha256")
UNKNOWN = {"unknown","unverified","unset","none","null","n/a","na","tbd","pending","missing","unknown_signer","unknown_sign"}

def _value(v):
    return isinstance(v,str) and bool(v) and v==v.strip() and v.casefold() not in UNKNOWN and not any(ord(c)<32 or ord(c)==127 for c in v)
def _path(v):
    if not _value(v) or "\\" in v or ":" in v: return False
    p=PurePosixPath(v)
    return not p.is_absolute() and ".." not in p.parts and p.as_posix()==v and v not in (".","")
def _https(v):
    if not _value(v):return False
    try:
        a=urlsplit(v)
        return a.scheme=="https" and bool(a.hostname) and a.username is None and a.password is None
    except ValueError:return False
def _sha(v): return isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) is not None

def _check_artifact(root, rel, expected):
    p=root / rel
    # No symlink path components, including to another location within root.
    if any((root.joinpath(*PurePosixPath(rel).parts[:i])).is_symlink() for i in range(1,len(PurePosixPath(rel).parts)+1)):
        return "artifact_symlink"
    try:
        if not p.is_file() or not p.resolve().is_relative_to(root): return "artifact_missing_or_outside"
        with p.open("rb") as f: actual=hashlib.file_digest(f,"sha256").hexdigest()
    except OSError: return "artifact_unreadable"
    return None if actual==expected else "artifact_hash_mismatch"

def _ledger(raw):
    # Existing ConsentLedger overwrites duplicate versioned keys on load.
    # Fail here before constructing it, not after the ambiguous record was lost.
    from isl_caption.qa_governance import ConsentLedger
    if not isinstance(raw,dict) or raw.get("schema_version")!="1.0.0" or not isinstance(raw.get("records"),list):
        raise ValueError("invalid ledger")
    records=raw["records"]
    if type(raw.get("record_count")) is not int or raw["record_count"]!=len(records): raise ValueError("ledger count mismatch")
    keys=set()
    for r in records:
        if not isinstance(r,dict) or not _value(r.get("signer_id")) or not _value(r.get("consent_version")) or r.get("status") not in ("active","revoked","expired","pending"): raise ValueError("invalid ledger key")
        key=(r["signer_id"].casefold(),r["consent_version"].casefold())
        if key in keys: raise ValueError("duplicate ledger key")
        keys.add(key)
    return ConsentLedger.from_dict(raw)

def audit_evaluation_manifest(manifest, ledger_json, *, artifact_root):
    """Read-only preflight. All reported row numbers are zero-based; never emits IDs.

    Local artifact verification occurs only after all metadata checks pass.
    Source SHA is a reviewer attestation; this function never reads source video.
    """
    errors=defaultdict(set)
    def err(code,row=-1): errors[code].add(row)
    entries=manifest.get("entries") if isinstance(manifest,Mapping) else None
    if not isinstance(entries,list) or not entries:
        err("missing_entries");entries=[]
    try: validate_manifest(manifest,track="commercial")
    except (ValueError,TypeError,AttributeError): err("commercial_license_gate_failed")
    try: ledger=_ledger(ledger_json)
    except (ValueError,TypeError,KeyError,ImportError,AttributeError): ledger=None;err("invalid_consent_ledger")
    now=datetime.now(timezone.utc)
    groups=defaultdict(list); partitions={s:[] for s in SPLITS}; gloss_sets={s:set() for s in SPLITS}
    signer_aliases=defaultdict(set)
    def add(key,value,idx,split):
        groups[(key,value)].append((idx,split))
    for i,e in enumerate(entries):
        if not isinstance(e,dict):
            err("malformed_row",i);continue
        for field in REQUIRED:
            if not _value(e.get(field)):err("missing_or_invalid_"+field,i)
        for h in HASHES:
            if not _sha(e.get(h)):err("invalid_"+h,i)
        for p in ("source_video_path","pose_path","preview_path"):
            if not _path(e.get(p)):err("invalid_"+p,i)
        if not _https(e.get("source_url")):
            err("source_url_not_https",i)
        if e.get("commercial_safe") is not True:err("commercial_flag_not_true",i)
        if e.get("signer_consent_verified") is not True:err("consent_not_attested",i)
        if e.get("example_only") is not None and e.get("example_only") is not False:err("example_only_or_invalid_flag",i)
        split=e.get("official_split")
        if split not in SPLITS:err("invalid_split",i);split=None
        else:
            partitions[split].append(i)
            if _value(e.get("gloss")):gloss_sets[split].add(e["gloss"].upper())
        # Exact duplicates are blocked even within a split (metric inflation).
        # Global alias and reviewed recording/content groups must be curated
        # across all source datasets; spelling/case is conservatively normalized.
        for f in ("id","source_sha256","pose_sha256","preview_sha256","pose_path","preview_path","reviewed_content_group_id"):
            if _value(e.get(f)): add(f,e[f].casefold(),i,split)
        for f in ("pose_sha256","preview_sha256"):
            if _value(e.get(f)):add("artifact_sha256",e[f].casefold(),i,split)
        for f in ("pose_path","preview_path"):
            if _value(e.get(f)):add("artifact_path",e[f].casefold(),i,split)
        for f in ("source_clip_id","source_video_path"):
            if _value(e.get(f)) and _value(e.get("source_dataset")):add(f,(e["source_dataset"].casefold(),e[f].casefold()),i,split)
        for f in ("signer_id","signer_group_id","recording_group_id"):
            if _value(e.get(f)):add(f,e[f].casefold(),i,split)
        if _value(e.get("signer_id")) and _value(e.get("signer_group_id")):
            signer_aliases[e["signer_id"].casefold()].add(e["signer_group_id"].casefold())
        if ledger is not None and _value(e.get("signer_id")) and _value(e.get("consent_version")):
            good,reason,record=ledger.evaluate_entry(e,require_commercial=True,at=now)
            if not good:err(reason or "consent_denied",i)
            elif record.scope!=SCOPE:err("consent_scope_not_reviewed_for_ml",i)
            # A revoked version elsewhere for this signer requires independent
            # reconciliation before claiming fresh evaluation permission.
            if any(r.effective_status(at=now)=="revoked" for r in ledger.list_records(e["signer_id"])):
                err("signer_revocation_requires_reconciliation",i)
    for (kind,value),rows in groups.items():
        if len(rows)<2:continue
        idxs=[i for i,s in rows]
        if kind not in ("signer_id","signer_group_id","recording_group_id"):
            for i in idxs:err("duplicate_"+kind,i)
        if len({s for i,s in rows if s is not None})>1:
            for i in idxs:err("cross_split_"+kind,i)
        if kind=="signer_id" and len(signer_aliases[value])>1:
            for i in idxs:err("conflicting_signer_group",i)
    for s in SPLITS:
        if not partitions[s]:err("empty_"+s)
    for s in ("validation","test"):
        unseen=gloss_sets[s]-gloss_sets["train"]
        if unseen:
            for i in partitions[s]:
                if _value(entries[i].get("gloss")) and entries[i]["gloss"].upper() in unseen:err("heldout_gloss_absent_from_train",i)
    artifact_checks=0
    if not errors:
        try:root=Path(artifact_root).resolve(strict=True)
        except (OSError,TypeError):root=None;err("artifact_root_invalid")
        if root is not None and not root.is_dir():err("artifact_root_invalid")
        if not errors:
            for i,e in enumerate(entries):
                for stem in ("pose","preview"):
                    rel=e[stem+"_path"]
                    expected_suffix=".pose" if stem=="pose" else ".preview.json"
                    if not rel.endswith(expected_suffix):err("artifact_extension_not_expected",i);continue
                    code=_check_artifact(root,rel,e[stem+"_sha256"])
                    artifact_checks+=1
                    if code:err(code,i)
    # No usable partition output on any error, even when other rows are valid.
    return {"gate_version":VERSION,"passed":not errors,"checked_at_utc":now.isoformat(),"row_count":len(entries),
            "split_counts":{s:len(partitions[s]) for s in SPLITS},"artifact_checks":artifact_checks,
            "errors":[{"code":k,"rows":sorted(i for i in v if i>=0),"count":len(v)} for k,v in sorted(errors.items())],
            "consistent_partition_row_indices":partitions if not errors else None,
            "claim_limit":"Metadata consistency, declared consent and local file-byte checks only; not identity/rights/native-accuracy verification."}

def _read_json(path):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError("duplicate JSON field")
            d[k]=v
        return d
    raw=Path(path).read_bytes()
    return json.loads(raw.decode("utf-8"),object_pairs_hook=pairs),hashlib.sha256(raw).hexdigest()

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True);p.add_argument("--consent-ledger",required=True)
    args=p.parse_args(argv)
    try:
        manifest,mhash=_read_json(args.manifest);ledger,lhash=_read_json(args.consent_ledger)
        report=audit_evaluation_manifest(manifest,ledger,artifact_root=Path(args.manifest).parent)
        report["manifest_sha256"]=mhash;report["consent_ledger_sha256"]=lhash
    except (ValueError,OSError,TypeError):
        report={"gate_version":VERSION,"passed":False,"errors":[{"code":"invalid_input_file"}],"consistent_partition_row_indices":None}
    print(json.dumps(report,indent=2,sort_keys=True))
    return 0 if report["passed"] else 2

if __name__=="__main__":raise SystemExit(main())
