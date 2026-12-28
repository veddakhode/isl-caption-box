"""Offline metadata-only delivery package integrity gate; never a release approval."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from .qa_governance import ConsentLedger
from .schema import CaptionPlan
from .pose_io import _find_active_cue_and_token
from .subtitles import parse_subtitles

VERSION="delivery_manifest_v1"
EVIDENCE_VERSION="delivery_evidence_v1"
RECEIPT_VERSION="delivery_renderer_receipt_v1"
SCOPE="enterprise_caption_delivery"
CLAIM_LIMIT=("Metadata and exact local file-byte consistency only; no independently verified rights, "
             "actual render provenance, reproducible re-render, signing accuracy or release approval.")
MAX_INPUT=1_000_000
MAX_ARTIFACT=128*1024*1024
MAX_TOTAL=256*1024*1024
ROLES={"lesson_source","caption_input","caption_plan","renderer_build","renderer_receipt","export"}
ART={"path","sha256","byte_size"}
REF={"rights_id","rights_version"}
CAPTURE=ART|REF|{"capture_id","gloss","source_kind","origin_evidence_id","signer_id","consent_version"}
MANIFEST={"schema_version","data_kind","package_id","lesson_id","lesson_revision","created_at","review_id","review_version",
          "renderer_build_id","artifacts","settings","captures","coverage"}
COVERAGE={"cue_id","start_sec","end_sec","state","token_capture_ids"}
SETTINGS={"format","width","height","fps","frame_count"}
RIGHTS={"rights_id","rights_version","artifact_kind","artifact_id","sha256","scope","basis","evidence_id",
        "commercial_permitted","derivative_export_permitted","redistribution_permitted","status","reviewed_at","expires_at","revoked_at"}
REVIEW={"review_id","review_version","package_id","lesson_id","lesson_revision","manifest_sha256",
        "reviewer_id","review_evidence_id","checks","status","reviewed_at","expires_at","revoked_at"}
CHECKS={"caption_timing_reviewed","coverage_disclosures_reviewed","renderer_identity_reviewed",
        "output_integrity_reviewed","rehearsal_playback_reviewed","performance_reviewed","delivery_scope_reviewed"}
RECEIPT={"schema_version","renderer_build_id","rendered_at","settings","artifact_sha256"}
PLAN={"version","source_language","source_language_label","translation_backend","fps","duration_sec","cues","frames","warnings"}
SUFFIX={"lesson_source":{".mp4",".webm",".mov"},"caption_input":{".srt",".vtt"},
        "caption_plan":{".json"},"renderer_build":{".zip",".tar",".gz",".js",".mjs"},
        "renderer_receipt":{".json"},"export":{".webm",".mov",".mp4"},"capture":{".pose",".json"}}
LIMIT={"caption_input":256_000,"caption_plan":16_000_000,"renderer_receipt":64_000}
UNKNOWN={"unknown","unverified","unset","none","null","n/a","na","tbd","pending","missing"}

class _Blocked(Exception): pass
def req(ok,code):
    if not ok: raise _Blocked(code)
def keys(x,k):return isinstance(x,dict) and set(x)==k
def ident(x):return isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}",x) is not None and x.casefold() not in UNKNOWN
def sha(x):return isinstance(x,str) and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def number(x):return type(x) in (int,float) and math.isfinite(x)
def when(x):
    if not isinstance(x,str) or len(x)>64:raise ValueError("bad timestamp")
    d=datetime.fromisoformat(x.replace("Z","+00:00") if x.endswith("Z") else x)
    if d.tzinfo is None:raise ValueError("offset required")
    return d.astimezone(timezone.utc)
def revoked(r):return r["status"]=="revoked" or r["revoked_at"] is not None
def current(r,now):return r["status"]=="approved" and not revoked(r) and when(r["reviewed_at"])<=now<when(r["expires_at"])
def dates(r,code):
    try:
        req(r["status"] in ("approved","pending","expired","revoked") and when(r["reviewed_at"])<when(r["expires_at"]),code)
        if r["revoked_at"] is not None:when(r["revoked_at"])
    except (ValueError,TypeError,OverflowError):raise _Blocked(code) from None
def delivery_manifest_digest(manifest):
    """Canonical manifest digest; per-role hashes bind exact raw artifact bytes."""
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def decode(raw):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError("duplicate field")
            d[k]=v
        return d
    def reject(_):raise ValueError("nonfinite JSON")
    return json.loads(raw.decode("utf-8"),object_pairs_hook=pairs,parse_constant=reject)
def artifact(a,role,extra=frozenset()):
    code="invalid_artifact_metadata"
    req(keys(a,ART|set(extra)),code)
    rel=a["path"]
    req(isinstance(rel,str) and re.fullmatch(r"[A-Za-z0-9._/-]{1,240}",rel) is not None,code)
    p=PurePosixPath(rel)
    req(not p.is_absolute() and ".." not in p.parts and p.as_posix()==rel and p.suffix.lower() in SUFFIX[role],code)
    req(sha(a["sha256"]) and type(a["byte_size"]) is int and 0<a["byte_size"]<=LIMIT.get(role,MAX_ARTIFACT),code)
def read_artifact(root,a,retain=False):
    """Bound reads and reject escapes/symlinks/nonregular/mutating files (private local root)."""
    rel=PurePosixPath(a["path"]);p=root.joinpath(*rel.parts)
    fingerprint=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    try:
        req(not any(root.joinpath(*rel.parts[:i]).is_symlink() for i in range(1,len(rel.parts)+1)),"artifact_symlink")
        req(p.resolve(strict=True).is_relative_to(root),"artifact_outside_root")
        before=p.stat()
        req(stat.S_ISREG(before.st_mode),"artifact_not_regular")
        req(before.st_size==a["byte_size"],"artifact_size_mismatch")
        fd=os.open(p,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0))
        with os.fdopen(fd,"rb") as f:
            req(fingerprint(os.fstat(f.fileno()))==fingerprint(before),"artifact_changed")
            h=hashlib.sha256();data=bytearray() if retain else None;remaining=a["byte_size"]
            while remaining:
                chunk=f.read(min(1<<20,remaining));req(bool(chunk),"artifact_size_mismatch")
                remaining-=len(chunk);h.update(chunk)
                if data is not None:data.extend(chunk)
            req(not f.read(1),"artifact_size_mismatch")
            req(fingerprint(os.fstat(f.fileno()))==fingerprint(before),"artifact_changed")
        req(fingerprint(p.stat())==fingerprint(before),"artifact_changed")
        req(h.hexdigest()==a["sha256"],"artifact_hash_mismatch")
    except (OSError,ValueError,RuntimeError):raise _Blocked("artifact_missing_or_unreadable") from None
    return bytes(data) if data is not None else None
def unique(rows,k,ids,code):
    req(isinstance(rows,list) and len(rows)<=4000,code);out={};seen=set()
    for r in rows:
        req(keys(r,k) and all(ident(r[v]) for v in ids),code)
        t=tuple(r[v] for v in ids);norm=tuple(v.casefold() for v in t)
        req(norm not in seen,"duplicate_"+code);seen.add(norm);out[t]=r
    return out
def settings(s):
    req(keys(s,SETTINGS) and s["format"] in ("webm","mov","mp4")
        and all(type(s[k]) is int for k in ("width","height","fps","frame_count"))
        and 1<=s["width"]<=4096 and 1<=s["height"]<=4096 and 1<=s["fps"]<=60
        and 1<=s["frame_count"]<=18000,"invalid_export_settings")

def ledger(raw):
    code="invalid_consent_ledger"
    req(isinstance(raw,dict) and set(raw) in ({"schema_version","record_count","records"},
                                             {"schema_version","record_count","records","updated_at"})
        and raw["schema_version"]=="1.0.0" and isinstance(raw["records"],list) and type(raw["record_count"]) is int
        and raw["record_count"]==len(raw["records"])<=4000,code)
    required={"signer_id","consent_version","scope","commercial_permitted","granted_at","status"}
    optional={"revoked_at","expires_at","notes"}
    seen=set()
    for r in raw["records"]:
        req(isinstance(r,dict) and required<=set(r)<=required|optional and ident(r["signer_id"])
            and ident(r["consent_version"]) and isinstance(r["scope"],str) and len(r["scope"])<=256
            and type(r["commercial_permitted"]) is bool and r["status"] in ("active","pending","expired","revoked"),code)
        k=(r["signer_id"].casefold(),r["consent_version"].casefold());req(k not in seen,code);seen.add(k)
        try:
            when(r["granted_at"])
            for field in ("revoked_at","expires_at"):
                if r.get(field) is not None:when(r[field])
        except (ValueError,TypeError,OverflowError):raise _Blocked(code) from None
    try:return ConsentLedger.from_dict(raw)
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError):raise _Blocked(code) from None

def parse_plan(raw):
    code="invalid_caption_plan"
    try:
        v=decode(raw)
        req(keys(v,PLAN) and type(v["fps"]) is int and isinstance(v["cues"],list)
            and 0<len(v["cues"])<=600 and isinstance(v["frames"],list) and 0<len(v["frames"])<=9001
            and number(v["duration_sec"]) and 0<v["duration_sec"]<=300,code)
        req(all(isinstance(c,dict) and type(c.get("index")) is int and isinstance(c.get("gloss_tokens"),list)
                for c in v["cues"]),code)
        req(sum(len(c["gloss_tokens"]) for c in v["cues"])<=12000,code)
        p=CaptionPlan.from_dict(v)
        req(p.to_dict()==v,code) # canonical payload, no legacy coercions or unknown fields
        ids={c.id for c in p.cues}
        req(len(ids)==len(p.cues) and all(ident(c.id) for c in p.cues)
            and all(f.t<=p.duration_sec+1e-4 and (f.cue_id is None or f.cue_id in ids) for f in p.frames),code)
        return p
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError,UnicodeError):
        raise _Blocked(code) from None

def export_frame_count(plan):
    """Mirror the current overlay exporter; not the producer grid length."""
    return max(1,math.ceil(plan.duration_sec*plan.fps-1e-9))

def reconcile_frame_timeline(plan):
    """Match producer grid and labels; only output-bearing frames support candidates.

    Inclusive boundaries/first matching cue follow the producer. Internal token
    gaps or overlaps are rejected rather than trusting its fallback token label.
    Adjacent cues can share endpoints, actual positive overlap is unavailable.
    This validates metadata, not whether pose values depict the claimed gloss.
    """
    for cue in plan.cues:
        prev=cue.start_sec
        for token in cue.gloss_tokens:
            req(number(token.start_sec) and number(token.end_sec)
                and token.start_sec==prev and token.start_sec<token.end_sec<=cue.end_sec,
                "invalid_token_timeline")
            prev=token.end_sec
        req(not cue.gloss_tokens or prev==cue.end_sec,"invalid_token_timeline")
    count=max(1,math.ceil(plan.duration_sec*plan.fps)+1)
    req(len(plan.frames)==count,"frame_timeline_mismatch")
    sampled=set()
    for i,frame in enumerate(plan.frames):
        t=min(plan.duration_sec,round(i/float(plan.fps),4))
        cue,tok,idx=_find_active_cue_and_token(t,plan.cues)
        req((frame.t,frame.cue_id,frame.active_gloss,frame.active_token_type)==
            (t,cue.id if cue else None,tok.gloss if tok else None,tok.token_type if tok else None),
            "frame_timeline_mismatch")
        if i<export_frame_count(plan) and cue is not None and tok is not None and idx is not None and tok.start_sec<=t<tok.end_sec:
            sampled.add((cue.id,idx))
    overlap={a.id for a in plan.cues for b in plan.cues if a.id!=b.id and max(a.start_sec,b.start_sec)<min(a.end_sec,b.end_sec)}
    return sampled,overlap

def validate_manifest(m,now):
    req(keys(m,MANIFEST) and m["schema_version"]==VERSION and m["data_kind"]=="synthetic_only"
        and all(ident(m[k]) for k in ("package_id","lesson_id","lesson_revision","review_id","review_version","renderer_build_id")),
        "invalid_manifest")
    created=when(m["created_at"]);req(created<=now,"manifest_future");settings(m["settings"])
    a=m["artifacts"];req(keys(a,ROLES),"invalid_manifest")
    for role,item in a.items():
        extra=REF if role in ("lesson_source","caption_input") else set();artifact(item,role,extra)
        req(all(ident(item[k]) for k in extra),"invalid_rights_reference")
    req(PurePosixPath(a["export"]["path"]).suffix.lower()=="."+m["settings"]["format"],"export_format_mismatch")
    req(isinstance(m["captures"],list) and len(m["captures"])<=600,"invalid_captures")
    captures={};seen=set()
    for c in m["captures"]:
        artifact(c,"capture",CAPTURE-ART)
        req(all(ident(c[k]) for k in ("capture_id","origin_evidence_id","signer_id","consent_version","rights_id","rights_version"))
            and isinstance(c["gloss"],str) and 0<len(c["gloss"])<=128 and c["gloss"]==c["gloss"].strip()
            and not any(ord(x)<32 for x in c["gloss"]) and c["source_kind"]=="human_capture","invalid_capture_metadata")
        req(c["capture_id"].casefold() not in seen,"duplicate_capture")
        seen.add(c["capture_id"].casefold());captures[c["capture_id"]]=c
    all_art=[*a.values(),*captures.values()]
    req(sum(x["byte_size"] for x in all_art)<=MAX_TOTAL
        and len({x["path"].casefold() for x in all_art})==len(all_art)
        and len({x["sha256"] for x in all_art})==len(all_art),"artifact_budget_or_alias")
    req(isinstance(m["coverage"],list) and 0<len(m["coverage"])<=600,"invalid_coverage")
    coverage={};seen=set()
    for r in m["coverage"]:
        req(keys(r,COVERAGE) and ident(r["cue_id"]) and number(r["start_sec"]) and number(r["end_sec"])
            and 0<=r["start_sec"]<r["end_sec"]<=300 and r["state"] in ("captured_candidate","unavailable")
            and isinstance(r["token_capture_ids"],list) and len(r["token_capture_ids"])<=12000
            and all(k is None or (ident(k) and k in captures) for k in r["token_capture_ids"]),"invalid_coverage")
        req(r["cue_id"].casefold() not in seen,"duplicate_coverage");seen.add(r["cue_id"].casefold());coverage[r["cue_id"]]=r
    req(sum(len(r["token_capture_ids"]) for r in coverage.values())<=12000,"invalid_coverage")
    return a,captures,coverage,created

def validate_evidence(m,e,raw_ledger,a,captures,created,digest,now):
    req(keys(e,{"schema_version","rights","delivery_reviews"}) and e["schema_version"]==EVIDENCE_VERSION,"invalid_evidence")
    rights=unique(e["rights"],RIGHTS,("rights_id","rights_version"),"rights_record")
    reviews=unique(e["delivery_reviews"],REVIEW,("review_id","review_version"),"delivery_review")
    for r in rights.values():
        req(ident(r["artifact_id"]) and ident(r["evidence_id"]) and sha(r["sha256"])
            and r["artifact_kind"] in ("lesson_source","caption_input","capture")
            and isinstance(r["scope"],str) and isinstance(r["basis"],str)
            and all(type(r[k]) is bool for k in ("commercial_permitted","derivative_export_permitted","redistribution_permitted")),
            "invalid_rights_record")
        dates(r,"invalid_rights_record")
    for r in reviews.values():
        req(all(ident(r[k]) for k in ("package_id","lesson_id","lesson_revision","reviewer_id","review_evidence_id"))
            and sha(r["manifest_sha256"]) and keys(r["checks"],CHECKS)
            and all(type(v) is bool for v in r["checks"].values()),"invalid_delivery_review")
        dates(r,"invalid_delivery_review")
    review=reviews.get((m["review_id"],m["review_version"]));req(review is not None,"delivery_review_missing")
    related=[r for r in reviews.values() if r["package_id"].casefold()==m["package_id"].casefold()
             or r["review_id"].casefold()==m["review_id"].casefold()
             or (r["lesson_id"].casefold(),r["lesson_revision"].casefold())==(m["lesson_id"].casefold(),m["lesson_revision"].casefold())]
    req(not any(revoked(r) for r in related),"delivery_review_revocation_requires_reconciliation")
    req(current(review,now) and all(review["checks"].values()) and review["package_id"]==m["package_id"]
        and review["lesson_id"]==m["lesson_id"] and review["lesson_revision"]==m["lesson_revision"]
        and created<=when(review["reviewed_at"]),"delivery_review_not_current")
    req(review["manifest_sha256"]==digest,"delivery_review_digest_mismatch")
    req(not any(r is not review and when(r["reviewed_at"])>=when(review["reviewed_at"]) for r in related),"delivery_review_stale")
    l=ledger(raw_ledger);accepted_rights=[];accepted_consents=[]
    for kind,i,item in [("lesson_source",m["lesson_id"],a["lesson_source"]),("caption_input",m["lesson_id"],a["caption_input"]),
                        *(("capture",cid,c) for cid,c in captures.items())]:
        r=rights.get((item["rights_id"],item["rights_version"]));req(r is not None,"rights_version_missing")
        related=[x for x in rights.values() if x["rights_id"].casefold()==item["rights_id"].casefold()
                 or x["sha256"]==item["sha256"] or (x["artifact_kind"]==kind and x["artifact_id"].casefold()==i.casefold())]
        req(not any(revoked(x) for x in related),"rights_revocation_requires_reconciliation")
        req(r["artifact_kind"]==kind and r["artifact_id"]==i and r["sha256"]==item["sha256"]
            and current(r,now) and r["scope"]==SCOPE
            and r["basis"] in ("creator_owned_with_release","explicit_written_permission","reviewed_permissive_license")
            and all(r[k] is True for k in ("commercial_permitted","derivative_export_permitted","redistribution_permitted")),
            "rights_not_current_or_wrong_artifact")
        req(not any(x is not r and when(x["reviewed_at"])>=when(r["reviewed_at"]) for x in related),"rights_version_stale")
        accepted_rights.append(r)
        if kind=="capture":
            records=[rec for rec in l.list_records() if rec.signer_id.casefold()==item["signer_id"].casefold()]
            req(not any(rec.effective_status(at=now)=="revoked" for rec in records),"signer_revocation_requires_reconciliation")
            ok,_,rec=l.evaluate_entry(item,require_commercial=True,at=now)
            req(ok and rec is not None and rec.scope==SCOPE,"consent_not_current_or_wrong_scope")
            req(not any(other is not rec and when(other.granted_at)>=when(rec.granted_at) for other in records),"consent_version_stale")
            accepted_consents.append(rec)
    return accepted_rights,accepted_consents

def audit_delivery(manifest,evidence,consent_ledger,*,artifact_root):
    """Read-only fail-closed metadata and byte consistency, redacted report."""
    now=datetime.now(timezone.utc);checked=0;counts={"captured_candidate":0,"unavailable":0};digest=None
    try:
        a,captures,coverage,created=validate_manifest(manifest,now)
        digest=delivery_manifest_digest(manifest)
        rights,consents=validate_evidence(manifest,evidence,consent_ledger,a,captures,created,digest,now)
        try:
            root=Path(artifact_root).resolve(strict=True);req(root.is_dir(),"invalid_artifact_root")
        except (OSError,RuntimeError,TypeError):raise _Blocked("invalid_artifact_root") from None
        def read(item,retain=False):
            nonlocal checked
            checked+=1
            return read_artifact(root,item,retain)
        # Check exact small files first. Reject stale/mismatched plans before large media reads.
        plan=parse_plan(read(a["caption_plan"],True));raw=read(a["caption_input"],True)
        try:
            fmt=PurePosixPath(a["caption_input"]["path"]).suffix.lower()[1:]
            _,source=parse_subtitles(raw.decode("utf-8"),fmt=fmt)
        except (ValueError,TypeError,UnicodeError,OverflowError,RecursionError):raise _Blocked("invalid_caption_input") from None
        req(len(source)==len(plan.cues) and all((r.index,r.start_sec,r.end_sec,r.text)==
            (c.index,c.start_sec,c.end_sec,c.source_text) for r,c in zip(source,plan.cues))
            and max(r.end_sec for r in source)==plan.duration_sec,"caption_input_plan_mismatch")
        req(set(coverage)=={c.id for c in plan.cues},"coverage_cue_mismatch")
        sampled,overlap=reconcile_frame_timeline(plan)
        used=set()
        for cue in plan.cues:
            row=coverage[cue.id]
            req((row["start_sec"],row["end_sec"])==(cue.start_sec,cue.end_sec)
                and len(row["token_capture_ids"])==len(cue.gloss_tokens),"coverage_timing_or_binding_mismatch")
            candidate=bool(cue.gloss_tokens) and cue.id not in overlap and all(
                t.pose_source=="lexicon" and t.pose_origin is None and (cue.id,i) in sampled
                for i,t in enumerate(cue.gloss_tokens))
            mode="captured_candidate" if candidate else "unavailable"
            req(row["state"]==mode,"coverage_claim_mismatch")
            for token,cid in zip(cue.gloss_tokens,row["token_capture_ids"]):
                # Bind even capture-labelled tokens in mixed/unavailable cues.
                # CaptionPlan cannot independently prove this claimed file identity.
                if token.pose_source=="lexicon":
                    req(cid is not None and cid in captures and captures[cid]["gloss"]==token.gloss,"capture_binding_mismatch")
                    used.add(cid)
                else:req(cid is None,"noncapture_binding")
            counts[mode]+=1
        req(used==set(captures),"unused_capture")
        s=manifest["settings"]
        req(s["fps"]==plan.fps and s["frame_count"]==export_frame_count(plan),"export_plan_settings_mismatch")
        try:receipt=decode(read(a["renderer_receipt"],True))
        except (ValueError,TypeError,UnicodeError,RecursionError):raise _Blocked("invalid_renderer_receipt") from None
        expected={role:item["sha256"] for role,item in a.items() if role!="renderer_receipt"}
        expected["captures"]={cid:c["sha256"] for cid,c in captures.items()}
        req(keys(receipt,RECEIPT) and receipt["schema_version"]==RECEIPT_VERSION
            and receipt["renderer_build_id"]==manifest["renderer_build_id"] and receipt["settings"]==s
            and receipt["artifact_sha256"]==expected,"renderer_receipt_mismatch")
        settings(receipt["settings"]);rendered=when(receipt["rendered_at"])
        req(rendered<=created<=now and all(when(r["reviewed_at"])<=rendered for r in rights)
            and all(when(rec.granted_at)<=rendered and rec.effective_status(at=rendered)=="active" for rec in consents),
            "render_time_or_prior_permission_mismatch")
        for role in ("lesson_source","renderer_build","export"):read(a[role])
        for c in captures.values():read(c)
        state="metadata_preflight_passed";errors={}
    except _Blocked as exc:state="blocked";errors={str(exc):1}
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,UnicodeError,RecursionError):
        state="blocked";errors={"invalid_input":1}
    return {"schema_version":VERSION,"preflight_state":state,"artifact_checks":checked,
            "coverage_counts":counts if state=="metadata_preflight_passed" else None,
            "manifest_sha256":digest if state=="metadata_preflight_passed" else None,
            "verified_artifact_sha256":{role:a[role]["sha256"] for role in ("caption_plan","renderer_build","export")} if state=="metadata_preflight_passed" else None,
            "errors":errors,"publishable":False,"verified_signing":False,"deterministic_rerender_verified":False,
            "claim_limit":CLAIM_LIMIT}

def read_input(path):
    # Explicit input path, bounded regular JSON file only.
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_NONBLOCK",0)|getattr(os,"O_NOFOLLOW",0))
    with os.fdopen(fd,"rb") as f:
        s=os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size>MAX_INPUT:raise ValueError("invalid input file")
        raw=f.read(MAX_INPUT+1)
    if len(raw)>MAX_INPUT:raise ValueError("input too large")
    return decode(raw)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True);p.add_argument("--evidence",required=True);p.add_argument("--consent-ledger",required=True)
    args=p.parse_args(argv)
    try:r=audit_delivery(read_input(args.manifest),read_input(args.evidence),read_input(args.consent_ledger),
                         artifact_root=Path(args.manifest).parent)
    except (OSError,ValueError,TypeError,UnicodeError,RecursionError):
        r={"schema_version":VERSION,"preflight_state":"blocked","artifact_checks":0,"coverage_counts":None,
           "manifest_sha256":None,"errors":{"invalid_input_file":1},"publishable":False,"verified_signing":False,
           "deterministic_rerender_verified":False,"claim_limit":CLAIM_LIMIT}
    print(json.dumps(r,indent=2,sort_keys=True));return 0 if r["preflight_state"]=="metadata_preflight_passed" else 2

if __name__=="__main__":raise SystemExit(main())
