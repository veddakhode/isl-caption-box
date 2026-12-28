"""Offline Learn ISL lesson preflight; no teaching or publishing API."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .qa_governance import ConsentLedger

VERSION = "learn_isl_lesson_v1"
EVIDENCE_VERSION = "learn_isl_evidence_v1"
CONSENT_SCOPE = "learn_isl_public_product_teaching"
RIGHTS_SCOPE = "public_product_teaching"
LEVELS = ("foundation","beginner","intermediate","advanced")
CHECKS = {"objectives","concept_meaning","grammar_and_nmm","usage_context",
          "regional_variants","deaf_culture","practice_and_feedback","capture_quality"}
LESSON_KEYS = {"lesson_id","revision","review_version","level","title","objectives","context",
               "deaf_culture_notes","vocabulary","grammar_examples","practice"}
CAPTURE_KEYS = {"capture_id","source_kind","source_ref","origin_evidence_id","native_signer_verified","single_signer_verified",
                "media_path","media_sha256","signer_id","consent_version","rights_id","rights_version"}
RIGHT_KEYS = {"rights_id","rights_version","capture_id","media_sha256","source_ref","basis","terms_ref",
              "attribution","scope","commercial_permitted","redistribution_permitted","teaching_permitted",
              "evidence_id","status","reviewed_at","expires_at","revoked_at"}
REVIEW_KEYS = {"lesson_id","revision","review_version","lesson_sha256","reviewer_id","reviewer_evidence_id",
               "native_deaf_isl_educator_verified","deaf_led","checks","status","reviewed_at","expires_at","revoked_at"}
UNKNOWN = {"unknown","unverified","unset","none","null","n/a","na","tbd","pending","missing"}

def _text(v):
    return isinstance(v,str) and 0<len(v)<=4000 and v==v.strip() and v.casefold() not in UNKNOWN and not any(ord(c)<32 or ord(c)==127 for c in v)

def _id(v):
    return _text(v) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}",v) is not None

def _sha(v):
    return isinstance(v,str) and re.fullmatch(r"[0-9a-f]{64}",v) is not None

def _keys(v,expected):
    return isinstance(v,dict) and set(v)==expected

def _path(v):
    if not _text(v) or "\\" in v or ":" in v:return False
    p=PurePosixPath(v)
    return not p.is_absolute() and ".." not in p.parts and p.as_posix()==v and p.suffix.lower() in (".mp4",".webm")

def _time(v):
    if not isinstance(v,str):raise ValueError("invalid timestamp")
    t=datetime.fromisoformat(v.replace("Z","+00:00") if v.endswith("Z") else v)
    if t.tzinfo is None:raise ValueError("timezone required")
    return t.astimezone(timezone.utc)

def _current(r,now):
    try:return r["status"]=="approved" and r["revoked_at"] is None and _time(r["reviewed_at"])<=now<_time(r["expires_at"])
    except (ValueError,TypeError,KeyError,OverflowError):return False

def lesson_review_digest(lesson,linked_captures):
    """Bind whole lesson text/structure plus exact linked capture metadata."""
    obj={"lesson":lesson,"captures":sorted(linked_captures,key=lambda r:r["capture_id"])}
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def _ledger(raw):
    if not isinstance(raw,dict) or raw.get("schema_version")!="1.0.0" or not isinstance(raw.get("records"),list):raise ValueError("invalid ledger")
    if type(raw.get("record_count")) is not int or raw["record_count"]!=len(raw["records"]):raise ValueError("invalid record count")
    seen=set()
    for r in raw["records"]:
        if not isinstance(r,dict) or not _id(r.get("signer_id")) or not _id(r.get("consent_version")) or r.get("status") not in ("active","revoked","expired","pending"):raise ValueError("invalid record")
        k=(r["signer_id"].casefold(),r["consent_version"].casefold())
        if k in seen:raise ValueError("duplicate consent")
        seen.add(k)
    return ConsentLedger.from_dict(raw)

def _file_error(root,rel,expected):
    p=root/rel
    try:
        if any(root.joinpath(*PurePosixPath(rel).parts[:i]).is_symlink() for i in range(1,len(PurePosixPath(rel).parts)+1)):return "capture_symlink"
        if not p.is_file() or not p.resolve().is_relative_to(root):return "capture_missing_or_outside"
        with p.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
    except (OSError,RuntimeError):return "capture_unreadable"
    return None if actual==expected else "capture_hash_mismatch"

def _unique_records(rows,keys,id_fields,err,kind):
    out={};seen=set()
    for row in rows:
        if not _keys(row,keys) or not all(_id(row[k]) for k in id_fields):
            err("invalid_"+kind);continue
        key=tuple(row[k] for k in id_fields)
        normalized=tuple(s.casefold() for s in key)
        if normalized in seen:err("duplicate_"+kind);continue
        seen.add(normalized);out[key]=row
    return out

def audit_learn_isl(manifest,evidence,consent_ledger,*,artifact_root):
    """Read-only preflight. Always non-publishable; no private IDs or content returned."""
    errors=Counter();now=datetime.now(timezone.utc)
    def err(code):errors[code]+=1
    def report(state,count=0,checks=0):
        return {"schema_version":VERSION,"preflight_state":state,"checked_at_utc":now.isoformat(),"lesson_count":count,
                "artifact_checks":checks,"errors":dict(sorted(errors.items())),"learner_state":"empty" if state=="empty" else "blocked",
                "publishable":False,"claim_limit":"Metadata and local file-byte consistency only; actual rights, consent, Deaf-led native review and release approval required."}
    if not _keys(manifest,{"schema_version","lessons","captures"}) or manifest.get("schema_version")!=VERSION or not isinstance(manifest.get("lessons"),list) or not isinstance(manifest.get("captures"),list):
        err("invalid_manifest");return report("blocked")
    lessons=manifest["lessons"];captures=manifest["captures"]
    if not lessons:
        if captures:err("unlinked_captures");return report("blocked")
        return report("empty")
    if not _keys(evidence,{"schema_version","rights","pedagogy_reviews"}) or evidence.get("schema_version")!=EVIDENCE_VERSION or not isinstance(evidence.get("rights"),list) or not isinstance(evidence.get("pedagogy_reviews"),list):
        err("invalid_evidence");return report("blocked",len(lessons))
    try:ledger=_ledger(consent_ledger)
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError):ledger=None;err("invalid_consent_ledger")
    cm={};paths=set();hashes=set()
    for (cid,),c in _unique_records(captures,CAPTURE_KEYS,("capture_id",),err,"capture").items():
        if not all(_id(c[k]) for k in ("origin_evidence_id","signer_id","consent_version","rights_id","rights_version")) or not _text(c["source_ref"]) or not _path(c["media_path"]) or not _sha(c["media_sha256"]):
            err("invalid_capture");continue
        cm[cid]=c
        if c["media_path"].casefold() in paths or c["media_sha256"] in hashes:err("duplicate_capture_media")
        paths.add(c["media_path"].casefold());hashes.add(c["media_sha256"])
        if c["source_kind"]!="human_signed_recording" or c["native_signer_verified"] is not True or c["single_signer_verified"] is not True:err("not_reviewed_human_native_capture")
    rights=_unique_records(evidence["rights"],RIGHT_KEYS,("rights_id","rights_version"),err,"rights_record")
    reviews=_unique_records(evidence["pedagogy_reviews"],REVIEW_KEYS,("lesson_id","revision","review_version"),err,"pedagogy_record")
    for r in rights.values():
        if not all(_id(r[k]) for k in ("capture_id","evidence_id")) or not _sha(r["media_sha256"]) or not all(_text(r[k]) for k in ("source_ref","terms_ref","attribution")):err("invalid_rights_record")
    for r in reviews.values():
        if not all(_id(r[k]) for k in ("reviewer_id","reviewer_evidence_id")) or not _sha(r["lesson_sha256"]):err("invalid_pedagogy_record")
    for c in cm.values():
        r=rights.get((c["rights_id"],c["rights_version"]))
        if r is None:err("missing_rights_version")
        elif (r["capture_id"]!=c["capture_id"] or r["media_sha256"]!=c["media_sha256"] or r["source_ref"]!=c["source_ref"]
              or r["scope"]!=RIGHTS_SCOPE or r["basis"] not in ("creator_owned_with_release","explicit_written_permission","reviewed_permissive_license")
              or any(r[k] is not True for k in ("commercial_permitted","redistribution_permitted","teaching_permitted")) or not _current(r,now)):
            err("rights_not_current_or_not_product_teaching")
        if any((r["rights_id"].casefold()==c["rights_id"].casefold() or (_id(r["capture_id"]) and r["capture_id"].casefold()==c["capture_id"].casefold()) or r["media_sha256"]==c["media_sha256"]) and (r["status"]=="revoked" or r["revoked_at"] is not None) for r in rights.values()):
            err("rights_revocation_requires_reconciliation")
        if ledger is not None:
            ok,reason,rec=ledger.evaluate_entry({"signer_id":c["signer_id"],"consent_version":c["consent_version"],"commercial_safe":True},require_commercial=True,at=now)
            if not ok:err(reason or "consent_denied")
            elif rec.scope!=CONSENT_SCOPE:err("consent_scope_not_teaching")
            if any(rec.signer_id.casefold()==c["signer_id"].casefold() and rec.effective_status(at=now)=="revoked" for rec in ledger.list_records()):
                err("signer_revocation_requires_reconciliation")
    used=set()
    for (lid,),lesson in _unique_records(lessons,LESSON_KEYS,("lesson_id",),err,"lesson").items():
        if (not all(_id(lesson[k]) for k in ("revision","review_version")) or lesson["level"] not in LEVELS
            or not all(_text(lesson[k]) for k in ("title","context","deaf_culture_notes"))
            or not isinstance(lesson["objectives"],list) or not lesson["objectives"] or not all(_text(v) for v in lesson["objectives"])
            or not all(isinstance(lesson[k],list) and lesson[k] for k in ("vocabulary","grammar_examples","practice"))):
            err("invalid_lesson");continue
        linked=set();concepts=set();variants=set();valid=True
        for v in lesson["vocabulary"]:
            if not _keys(v,{"concept_id","meaning","usage_context","variants"}) or not _id(v["concept_id"]) or not _text(v["meaning"]) or not _text(v["usage_context"]) or not isinstance(v["variants"],list) or not v["variants"]:
                err("invalid_vocabulary");valid=False;continue
            if v["concept_id"].casefold() in concepts:err("duplicate_concept_id");valid=False
            concepts.add(v["concept_id"].casefold())
            for item in v["variants"]:
                if not _keys(item,{"variant_id","regional_context","capture_id"}) or not _id(item["variant_id"]) or not _text(item["regional_context"]) or not _id(item["capture_id"]):
                    err("invalid_variant");valid=False;continue
                if item["variant_id"].casefold() in {x.casefold() for x in variants}:err("duplicate_variant_id");valid=False
                variants.add(item["variant_id"]);linked.add(item["capture_id"])
        for g in lesson["grammar_examples"]:
            if not _keys(g,{"context","explanation","capture_id"}) or not _text(g["context"]) or not _text(g["explanation"]) or not _id(g["capture_id"]):
                err("invalid_grammar_example");valid=False;continue
            linked.add(g["capture_id"])
        for p in lesson["practice"]:
            if (not _keys(p,{"prompt","accepted_variant_ids","feedback"}) or not _text(p["prompt"]) or not _text(p["feedback"])
                or not isinstance(p["accepted_variant_ids"],list) or not p["accepted_variant_ids"] or not all(_id(v) and v in variants for v in p["accepted_variant_ids"])
                or len(set(p["accepted_variant_ids"]))!=len(p["accepted_variant_ids"])):
                err("invalid_practice");valid=False
        used.update(linked)
        if not linked or not linked.issubset(cm):err("missing_linked_capture");valid=False
        r=reviews.get((lid,lesson["revision"],lesson["review_version"]))
        if r is None:err("missing_pedagogy_version")
        elif not _current(r,now) or r["native_deaf_isl_educator_verified"] is not True or r["deaf_led"] is not True or not _keys(r["checks"],CHECKS) or any(x is not True for x in r["checks"].values()):
            err("pedagogy_not_current_or_deaf_led")
        elif valid:
            try:digest=lesson_review_digest(lesson,[cm[cid] for cid in linked])
            except (ValueError,TypeError,UnicodeError):err("invalid_review_digest_inputs")
            else:
                if digest!=r["lesson_sha256"]:err("lesson_review_digest_mismatch")
        if any(r["lesson_id"].casefold()==lid.casefold() and (r["status"]=="revoked" or r["revoked_at"] is not None) for r in reviews.values()):
            err("pedagogy_revocation_requires_reconciliation")
    if set(cm)-used:err("unlinked_captures")
    checks=0
    if not errors:
        try:root=Path(artifact_root).resolve(strict=True)
        except (OSError,TypeError,RuntimeError):root=None;err("artifact_root_invalid")
        if root is not None and not root.is_dir():err("artifact_root_invalid")
        if not errors:
            for c in cm.values():
                code=_file_error(root,c["media_path"],c["media_sha256"]);checks+=1
                if code:err(code)
    return report("blocked" if errors else "metadata_preflight_passed",len(lessons),checks)

def _read(path):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError("duplicate JSON field")
            d[k]=v
        return d
    raw=Path(path).read_bytes()
    return json.loads(raw.decode("utf8"),object_pairs_hook=pairs),hashlib.sha256(raw).hexdigest()

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True);p.add_argument("--evidence",required=True);p.add_argument("--consent-ledger",required=True)
    a=p.parse_args(argv)
    try:
        m,mhash=_read(a.manifest);e,ehash=_read(a.evidence);l,lhash=_read(a.consent_ledger)
        r=audit_learn_isl(m,e,l,artifact_root=Path(a.manifest).parent)
        r["input_sha256"]={"manifest":mhash,"evidence":ehash,"consent_ledger":lhash}
    except (ValueError,TypeError,OSError):r={"schema_version":VERSION,"preflight_state":"blocked","learner_state":"blocked","publishable":False,"errors":{"invalid_input_file":1}}
    print(json.dumps(r,indent=2,sort_keys=True))
    return 0 if r["preflight_state"] in ("empty","metadata_preflight_passed") else 2

if __name__=="__main__":raise SystemExit(main())
