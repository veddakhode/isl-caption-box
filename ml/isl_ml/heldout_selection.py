"""Opt-in offline selection contract; not wired to training or a security boundary.

Constructs immutable metadata snapshots only; real artifact bytes are rehashed by
the existing evaluation gate, not decoded, loaded into tensors, or copied.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Literal
from .evaluation_gate import VERSION as GATE_VERSION, SPLITS, _read_json, audit_evaluation_manifest

VERSION="heldout_selection_v1"
SPECIALS=("<PAD>","<BOS>","<EOS>","<UNK>")
Role=Literal["train","validation","test"]

class HeldoutSelectionError(ValueError):
    """No selection may be used when gate checks or immutable commitments fail."""

def _canonical(value)->bytes:
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")

def _sha(data:bytes)->str:
    return hashlib.sha256(data).hexdigest()

def _valid_sha(value)->bool:
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None

@dataclass(frozen=True,slots=True)
class FrozenTrainVocabulary:
    """Deterministic closed-vocabulary tokens; held-out rows cannot add tokens."""
    tokens:tuple[str,...]

    def __post_init__(self):
        if type(self.tokens) is not tuple or self.tokens[:4]!=SPECIALS:
            raise HeldoutSelectionError("invalid vocabulary")
        known=self.tokens[4:]
        if (not known or any(not isinstance(x,str) or not x or x!=x.strip().upper() or x in SPECIALS for x in known)
                or known!=tuple(sorted(set(known)))):
            raise HeldoutSelectionError("invalid train vocabulary tokens")

    def token_id(self,gloss:str)->int:
        if not isinstance(gloss,str) or not gloss.strip():
            raise HeldoutSelectionError("invalid gloss")
        normalized=gloss.strip().upper()
        if normalized in SPECIALS:
            raise HeldoutSelectionError("reserved token is not a gloss")
        try:return self.tokens.index(normalized)
        except ValueError as exc:raise HeldoutSelectionError("gloss outside frozen training vocabulary") from exc

    def encode(self,glosses:tuple[str,...],*,add_bos_eos=True)->tuple[int,...]:
        ids=tuple(self.token_id(g) for g in glosses)
        return (1,*ids,2) if add_bos_eos else ids

@dataclass(frozen=True,slots=True)
class PartitionCommitment:
    role:Role
    count:int
    sha256:str

@dataclass(frozen=True,slots=True)
class HeldoutPlan:
    schema_version:str
    gate_version:str
    manifest_sha256:str
    consent_ledger_sha256:str
    vocabulary:FrozenTrainVocabulary
    partition_commitments:tuple[PartitionCommitment,...]
    plan_sha256:str

@dataclass(frozen=True,slots=True)
class FinalTestAuthorization:
    """Caller attestation; not proof that checkpoint was trained or review occurred."""
    plan_sha256:str
    final_checkpoint_sha256:str
    selection_config_sha256:str
    finalization_id:str

@dataclass(frozen=True,slots=True)
class PartitionSelection:
    """Immutable selected entries and tokens only, never other partition records."""
    role:Role
    purpose:str
    plan_sha256:str
    partition_sha256:str
    row_indices:tuple[int,...]
    entries_json:bytes
    vocabulary:FrozenTrainVocabulary
    checked_at_utc:str
    final_checkpoint_sha256:str|None=None
    selection_config_sha256:str|None=None
    finalization_id:str|None=None

    def as_manifest(self)->dict:
        """Fresh working copy; editing it forfeits original commitment."""
        return {"entries":json.loads(self.entries_json)}

def _prepare(manifest_path,consent_ledger_path):
    """Never trust a supplied editable gate report: recompute from source snapshots."""
    try:
        manifest,mhash=_read_json(manifest_path)
        ledger,lhash=_read_json(consent_ledger_path)
        report=audit_evaluation_manifest(manifest,ledger,artifact_root=Path(manifest_path).parent)
        # Byte commitments intentionally fail on even whitespace-only input changes.
        if not report["passed"] or report["gate_version"]!=GATE_VERSION:
            raise HeldoutSelectionError("evaluation preflight denied")
        indices=report["consistent_partition_row_indices"]
        if not isinstance(indices,dict) or set(indices)!=set(SPLITS):
            raise HeldoutSelectionError("missing gate partitions")
        rows=manifest["entries"]
        seen=set()
        selections={}
        commits=[]
        for role in SPLITS:
            ix=indices[role]
            if (not isinstance(ix,list) or not ix or any(type(i) is not int or i<0 or i>=len(rows) or i in seen for i in ix)
                    or len(set(ix))!=len(ix) or ix!=sorted(ix)):
                raise HeldoutSelectionError("invalid gate partition indices")
            seen.update(ix)
            selected=[rows[i] for i in ix]
            if any(row["official_split"]!=role for row in selected):
                raise HeldoutSelectionError("gate partition conflict")
            payload=_canonical(selected)
            digest=_sha(_canonical({"role":role,"row_indices":ix,"entries":selected}))
            selections[role]=(tuple(ix),payload,digest)
            commits.append(PartitionCommitment(role,len(ix),digest))
        if seen!=set(range(len(rows))):raise HeldoutSelectionError("unpartitioned rows")
        train_rows=json.loads(selections["train"][1])
        glosses={row["gloss"].strip().upper() for row in train_rows}
        vocab=FrozenTrainVocabulary(SPECIALS+tuple(sorted(glosses)))
        # No novel or special gloss enters validation or test vocab.
        for role in SPLITS:
            for row in json.loads(selections[role][1]):vocab.token_id(row["gloss"])
        body={"schema_version":VERSION,"gate_version":GATE_VERSION,"manifest_sha256":mhash,
              "consent_ledger_sha256":lhash,"vocabulary":vocab.tokens,
              "partition_commitments":[{"role":c.role,"count":c.count,"sha256":c.sha256} for c in commits]}
        plan=HeldoutPlan(VERSION,GATE_VERSION,mhash,lhash,vocab,tuple(commits),_sha(_canonical(body)))
        return plan,selections,report["checked_at_utc"]
    except HeldoutSelectionError:raise
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
        raise HeldoutSelectionError("invalid held-out source snapshot") from exc

def build_heldout_plan(manifest_path,consent_ledger_path)->HeldoutPlan:
    """Recompute gate and bind exact manifest/ledger, split memberships and train vocab."""
    return _prepare(manifest_path,consent_ledger_path)[0]

def _open(plan,manifest_path,consent_ledger_path,role:Role,purpose:str,authorization=None):
    if not isinstance(plan,HeldoutPlan):raise HeldoutSelectionError("held-out plan required")
    # Gate rechecks current consent and current artifact hashes, and source bytes
    # must still match the plan exactly. Revocation or metadata edits deny access.
    current,selections,checked=_prepare(manifest_path,consent_ledger_path)
    if current!=plan:raise HeldoutSelectionError("held-out plan commitment changed")
    if role=="test":
        if (not isinstance(authorization,FinalTestAuthorization) or authorization.plan_sha256!=plan.plan_sha256
            or not _valid_sha(authorization.final_checkpoint_sha256)
            or not _valid_sha(authorization.selection_config_sha256)
            or not isinstance(authorization.finalization_id,str)
            or re.fullmatch("[A-Za-z0-9._-]{1,128}",authorization.finalization_id) is None):
            raise HeldoutSelectionError("explicit final-test authorization required")
    elif authorization is not None:
        raise HeldoutSelectionError("authorization only valid for final test")
    ix,entries,digest=selections[role]
    return PartitionSelection(role,purpose,plan.plan_sha256,digest,ix,entries,plan.vocabulary,checked,
        authorization.final_checkpoint_sha256 if authorization else None,
        authorization.selection_config_sha256 if authorization else None,
        authorization.finalization_id if authorization else None)

def open_train_selection(plan,manifest_path,consent_ledger_path)->PartitionSelection:
    """Only optimization/fit rows and immutable training-only vocabulary."""
    return _open(plan,manifest_path,consent_ledger_path,"train","optimization")

def open_validation_selection(plan,manifest_path,consent_ledger_path,*,purpose)->PartitionSelection:
    """Explicit model-selection role; never for fitting model or vocabulary."""
    if purpose!="model_selection":raise HeldoutSelectionError("validation is model-selection only")
    return _open(plan,manifest_path,consent_ledger_path,"validation",purpose)

def open_final_test_selection(plan,manifest_path,consent_ledger_path,*,purpose,authorization)->PartitionSelection:
    """Final evaluation only. Caller attests frozen checkpoint/config with digests.

    Repeated calls are not prevented: a durable experiment registry must enforce
    single final test use. This is not a model audit or security access control.
    """
    if purpose!="final_evaluation":raise HeldoutSelectionError("test is final-evaluation only")
    return _open(plan,manifest_path,consent_ledger_path,"test",purpose,authorization)
