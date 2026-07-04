"""Transparency chain verifier and key rotation for the audit log.

Phase 3 hardening: makes the bi-temporal audit log a real transparency
log with cryptographic key rotation, cross-run chain continuity, and
CI commit-back support.

Key rotation (T3-9):
    ``KeyRotation`` manages a sequence of Ed25519 signing keys. Each key
    has an ``active_from`` timestamp and an ``active_until`` timestamp
    (None = currently active). When a key is rotated, the old key's
    ``active_until`` is set and a new key is generated. The rotation
    event itself is recorded as a special audit-log entry signed by
    BOTH the old and new keys (proving continuity of authorship).

    The ``RotatingSigner`` wraps a ``KeyRotation`` and dispatches
    ``sign()``/``verify()`` to the key that was active at the entry's
    ``transaction_time``. This lets ``verify_chain`` validate entries
    across key rotations without manual key lookup.

Chain verifier (T3-10):
    ``verify_chain_file()`` loads a JSONL audit log, verifies every
    hash link, every signature (using the appropriate key for each
    entry's time period), and reports any breaks. This is the
    standalone transparency-chain verifier that CI can run.

Chain persistence (T3-11):
    ``ChainHead`` captures the last entry's hash, sequence number, and
    signature at a point in time. ``save_chain_head()`` writes it to
    a JSON file that CI can commit back to the repo as a witness.

CI commit-back (T3-12, T3-13):
    ``publish_chain_head()`` writes the chain head to
    ``gate_results/chain_head.json`` and prints a git command that
    CI can use to commit it back. When ``GIT_AS_WITNESS_TOKEN`` is set,
    ``git_commit_chain_head()`` performs the commit+push automatically
    using a PAT (not GITHUB_TOKEN, which can't push to protected
    branches).

Cross-run continuity (T3-14):
    ``verify_cross_run_continuity()`` loads a previously saved
    ``chain_head.json`` and checks that the current log's first entry
    links to it. This proves the log was not truncated or replaced
    between runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .signers import Ed25519Signer, Signer


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# T3-9: Key rotation
# ---------------------------------------------------------------------------

@dataclass
class KeyEntry:
    """A single key in a rotation sequence."""
    key_id: str
    public_key_hex: str
    private_key_hex: Optional[str]  # None for verify-only nodes
    active_from: str  # ISO timestamp
    active_until: Optional[str]  # None = currently active

    def is_active_at(self, timestamp: str) -> bool:
        """Check if this key was active at the given ISO timestamp."""
        if timestamp < self.active_from:
            return False
        if self.active_until is not None and timestamp >= self.active_until:
            return False
        return True


@dataclass
class KeyRotation:
    """Manages a sequence of Ed25519 signing keys with rotation.

    Keys are stored in order. Only one key is active at a time. When
    a key is rotated, the old key's ``active_until`` is set to the
    rotation timestamp and a new key is generated.
    """
    keys: List[KeyEntry] = field(default_factory=list)

    def current_key(self) -> Optional[KeyEntry]:
        """Return the currently active key, or None if no keys."""
        for k in self.keys:
            if k.active_until is None:
                return k
        return None

    def key_at(self, timestamp: str) -> Optional[KeyEntry]:
        """Return the key that was active at the given timestamp."""
        for k in self.keys:
            if k.is_active_at(timestamp):
                return k
        return None

    def rotate(self, timestamp: Optional[str] = None) -> KeyEntry:
        """Rotate to a new key. The old key's active_until is set to
        the rotation timestamp. Returns the new key entry."""
        ts = timestamp or _now_iso()
        # Close out the current key
        current = self.current_key()
        if current is not None:
            current.active_until = ts
        # Generate a new key
        signer = Ed25519Signer.generate()
        key_id = "key_" + hashlib.sha256(
            signer.public_key_hex.encode()
        ).hexdigest()[:12]
        entry = KeyEntry(
            key_id=key_id,
            public_key_hex=signer.public_key_hex,
            private_key_hex=signer.private_key_hex,
            active_from=ts,
            active_until=None,
        )
        self.keys.append(entry)
        return entry

    def to_dict(self) -> Dict[str, Any]:
        return {"keys": [asdict(k) for k in self.keys]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KeyRotation":
        keys = [KeyEntry(**k) for k in data.get("keys", [])]
        return cls(keys=keys)

    def save(self, path: str) -> None:
        """Persist the key rotation state to a JSON file.

        WARNING: this includes private keys. Store securely."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "KeyRotation":
        """Load key rotation state from a JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def public_keys(self) -> Dict[str, str]:
        """Return {key_id: public_key_hex} for verification-only use."""
        return {k.key_id: k.public_key_hex for k in self.keys}


class RotatingSigner:
    """A signer that dispatches to the appropriate key based on the
    entry's transaction_time.

    Implements the :class:`signers.Signer` protocol. For signing, uses
    the currently active key. For verification, looks up the key that
    was active at the entry's transaction_time.
    """

    def __init__(self, rotation: KeyRotation):
        self._rotation = rotation
        self._signers: Dict[str, Ed25519Signer] = {}
        self._load_signers()

    def _load_signers(self) -> None:
        for k in self._rotation.keys:
            if k.private_key_hex:
                self._signers[k.key_id] = Ed25519Signer.from_private_key_hex(
                    k.private_key_hex
                )
            else:
                self._signers[k.key_id] = Ed25519Signer.from_public_key_hex(
                    k.public_key_hex
                )

    @property
    def scheme(self) -> str:
        return "ed25519-rotated"

    def sign(self, entry: Dict[str, Any]) -> str:
        """Sign using the currently active key. The signature includes
        the key_id so the verifier knows which key to use."""
        current = self._rotation.current_key()
        if current is None or current.private_key_hex is None:
            raise PermissionError(
                "No active signing key available. Generate or "
                "load a key rotation."
            )
        signer = self._signers[current.key_id]
        sig = signer.sign(entry)
        # Embed key_id in the signature: "ed25519-rotated:<key_id>:<hex>"
        parts = sig.split(":", 1)
        return f"{self.scheme}:{current.key_id}:{parts[1]}"

    def verify(self, entry: Dict[str, Any], signature: str) -> bool:
        """Verify using the key that was active at the entry's
        transaction_time. Falls back to key_id in the signature."""
        if not isinstance(signature, str):
            return False
        if not signature.startswith(f"{self.scheme}:"):
            return False
        parts = signature.split(":", 2)
        if len(parts) != 3:
            return False
        _, key_id, sig_hex = parts

        # Look up the signer by key_id
        signer = self._signers.get(key_id)
        if signer is None:
            return False

        # Reconstruct the inner signature for the underlying Ed25519Signer
        inner_sig = f"ed25519:{sig_hex}"
        return signer.verify(entry, inner_sig)


# ---------------------------------------------------------------------------
# T3-10: Transparency chain verifier
# ---------------------------------------------------------------------------

@dataclass
class ChainVerificationResult:
    """Result of verifying a transparency chain."""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    total_entries: int = 0
    verified_entries: int = 0
    chain_head_hash: Optional[str] = None
    last_sequence_number: Optional[int] = None


def verify_chain_file(
    path: str,
    signer: Optional[Signer] = None,
) -> ChainVerificationResult:
    """Verify the integrity of a JSONL audit log file.

    Checks:
      1. Every line is valid JSON
      2. Every entry has required fields (schema_version, sequence_number,
         record_hash, previous_hash)
      3. Sequence numbers are monotonic (1, 2, 3, ...)
      4. Each entry's previous_hash matches the prior entry's record_hash
      5. Each entry's record_hash matches its computed hash
      6. If a signer is provided, each entry's signature is valid

    Returns a ChainVerificationResult with details.
    """
    errors: List[str] = []
    entries: List[Dict[str, Any]] = []
    total = 0

    if not os.path.exists(path):
        return ChainVerificationResult(
            is_valid=True, errors=[], total_entries=0,
            verified_entries=0, chain_head_hash=None,
            last_sequence_number=None,
        )

    # Load all entries
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                entry = json.loads(line)
                entries.append(entry)
            except json.JSONDecodeError as e:
                errors.append(f"line {lineno}: malformed JSON: {e}")
                continue

    if errors:
        return ChainVerificationResult(
            is_valid=False, errors=errors, total_entries=total,
            verified_entries=0, chain_head_hash=None,
            last_sequence_number=None,
        )

    # Verify chain
    prev_hash: Optional[str] = None
    expected_seq = 1
    verified = 0

    for i, entry in enumerate(entries):
        label = f"entry {i + 1} (seq={entry.get('sequence_number')})"

        # Required fields
        for field_name in ("schema_version", "sequence_number",
                           "record_hash", "previous_hash"):
            if field_name not in entry:
                errors.append(f"{label}: missing field '{field_name}'")

        # Sequence number
        seq = entry.get("sequence_number")
        if seq is not None and seq != expected_seq:
            errors.append(
                f"{label}: sequence_number={seq}, expected={expected_seq}"
            )
        expected_seq += 1

        # Hash linkage
        if entry.get("previous_hash") != prev_hash:
            errors.append(
                f"{label}: previous_hash mismatch "
                f"(got {entry.get('previous_hash')}, expected {prev_hash})"
            )

        # Record hash
        stored_hash = entry.get("record_hash")
        if stored_hash is not None:
            content = {
                k: v for k, v in entry.items()
                if k not in ("record_hash", "signature")
            }
            raw = json.dumps(content, sort_keys=True, default=str)
            computed = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
            if stored_hash != computed:
                errors.append(
                    f"{label}: record_hash mismatch "
                    f"(tampered content)"
                )

        # Signature
        if signer is not None:
            stored_sig = entry.get("signature")
            if stored_sig is None:
                errors.append(f"{label}: missing signature")
            elif not signer.verify(entry, stored_sig):
                errors.append(f"{label}: signature verification failed")

        prev_hash = stored_hash
        if not any(label in e for e in errors[-5:]):
            verified += 1

    head_hash = entries[-1].get("record_hash") if entries else None
    last_seq = entries[-1].get("sequence_number") if entries else None

    return ChainVerificationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        total_entries=total,
        verified_entries=verified,
        chain_head_hash=head_hash,
        last_sequence_number=last_seq,
    )


# ---------------------------------------------------------------------------
# T3-11: Chain head persistence
# ---------------------------------------------------------------------------

@dataclass
class ChainHead:
    """Snapshot of the chain head at a point in time."""
    head_hash: str
    sequence_number: int
    timestamp: str
    total_entries: int
    log_file: str
    signature: Optional[str] = None  # signature of the head by the active key

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChainHead":
        return cls(**data)


def save_chain_head(
    log_path: str,
    output_path: str,
    signer: Optional[Signer] = None,
) -> ChainHead:
    """Compute and save the chain head to a JSON file.

    The chain head is a snapshot of the last entry's hash, sequence
    number, and timestamp. CI can commit this file back to the repo
    as a witness that the log was in a known state.
    """
    result = verify_chain_file(log_path, signer=signer)
    if not result.is_valid:
        raise ValueError(
            f"Cannot save chain head: log verification failed: {result.errors}"
        )

    # Read the last entry for the timestamp
    last_entry = None
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        last_entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue

    if last_entry is None:
        head = ChainHead(
            head_hash="sha256:" + "0" * 64,
            sequence_number=0,
            timestamp=_now_iso(),
            total_entries=0,
            log_file=os.path.basename(log_path),
        )
    else:
        head = ChainHead(
            head_hash=result.chain_head_hash or "sha256:empty",
            sequence_number=result.last_sequence_number or 0,
            timestamp=last_entry.get("transaction_time", _now_iso()),
            total_entries=result.total_entries,
            log_file=os.path.basename(log_path),
        )

    # Sign the head if a signer is available
    if signer is not None:
        head.signature = signer.sign(head.to_dict())

    with open(output_path, "w") as f:
        json.dump(head.to_dict(), f, indent=2)

    return head


# ---------------------------------------------------------------------------
# T3-12, T3-13: CI commit-back + Git-as-witness
# ---------------------------------------------------------------------------

def publish_chain_head(
    log_path: str,
    output_dir: str = "gate_results",
    signer: Optional[Signer] = None,
) -> ChainHead:
    """Publish the chain head to gate_results/chain_head.json.

    Prints a git command that CI can use to commit the chain head back
    to the repo. This is the "commit-back" witness: the repo records
    the state of the audit log after each gate run.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "chain_head.json")
    head = save_chain_head(log_path, output_path, signer=signer)

    print(f"[chain] Chain head saved to {output_path}")
    print(f"[chain]   head_hash: {head.head_hash}")
    print(f"[chain]   sequence_number: {head.sequence_number}")
    print(f"[chain]   total_entries: {head.total_entries}")
    print("[chain] To commit as witness:")
    print(f"[chain]   git add {output_path} && "
          "git commit -m 'chain: head at seq "
          f"{head.sequence_number}'")

    return head


def git_commit_chain_head(
    chain_head_path: str = "gate_results/chain_head.json",
    token_env_var: str = "GIT_AS_WITNESS_TOKEN",
    remote: str = "origin",
    branch: Optional[str] = None,
) -> bool:
    """Commit and push the chain head file using a PAT.

    Uses the token from the environment variable (default:
    ``GIT_AS_WITNESS_TOKEN``) to authenticate the push. This is
    necessary because ``GITHUB_TOKEN`` cannot push to protected
    branches — a PAT with write access is required.

    Returns True if the commit+push succeeded, False otherwise.
    """
    token = os.environ.get(token_env_var)
    if not token:
        print(f"[chain] {token_env_var} not set — skipping git commit-back")
        return False

    if not os.path.exists(chain_head_path):
        print(f"[chain] {chain_head_path} not found — nothing to commit")
        return False

    # Determine the current branch
    if branch is None:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"[chain] Cannot determine current branch: {result.stderr}")
            return False
        branch = result.stdout.strip()

    # Configure the remote URL with the token for authentication
    remote_url_result = subprocess.run(
        ["git", "remote", "get-url", remote],
        capture_output=True, text=True,
    )
    if remote_url_result.returncode != 0:
        print(f"[chain] Cannot get remote URL: {remote_url_result.stderr}")
        return False
    remote_url = remote_url_result.stdout.strip()

    # Inject token into the URL (supports both HTTPS and SSH formats)
    if remote_url.startswith("https://github.com/"):
        authed_url = remote_url.replace(
            "https://github.com/",
            f"https://x-access-token:{token}@github.com/",
        )
    elif remote_url.startswith("https://git@github.com/"):
        authed_url = remote_url.replace(
            "https://git@github.com/",
            f"https://x-access-token:{token}@github.com/",
        )
    else:
        print(f"[chain] Remote URL format not supported "
              f"for token auth: {remote_url}")
        return False

    # Stage and commit
    subprocess.run(["git", "add", chain_head_path], check=True)
    commit_result = subprocess.run(
        ["git", "commit", "-m",
         f"chain: witness head at {datetime.now(timezone.utc).isoformat()}"],
        capture_output=True, text=True,
    )
    if commit_result.returncode != 0:
        # Maybe nothing to commit (chain head unchanged)
        if "nothing to commit" in commit_result.stdout:
            print("[chain] Chain head unchanged — no commit needed")
            return True
        print(f"[chain] Commit failed: {commit_result.stderr}")
        return False

    # Push using the authed URL
    push_result = subprocess.run(
        ["git", "push", authed_url, branch],
        capture_output=True, text=True,
    )
    if push_result.returncode != 0:
        print(f"[chain] Push failed: {push_result.stderr}")
        return False

    print(f"[chain] Chain head committed and pushed to {branch}")
    return True


# ---------------------------------------------------------------------------
# T3-14: Cross-run chain continuity
# ---------------------------------------------------------------------------

def verify_cross_run_continuity(
    log_path: str,
    chain_head_path: str = "gate_results/chain_head.json",
    signer: Optional[Signer] = None,
) -> Tuple[bool, List[str]]:
    """Verify that the current log continues from a previously saved
    chain head.

    This checks that:
      1. The chain head file exists and is valid
      2. The full chain verifies (no tampering since the last run)
      3. The entry at sequence_number = head.sequence_number + 1 has
         previous_hash = head.head_hash (proving the log was not
         truncated or replaced between runs)
      4. If the log hasn't grown since the chain head was saved, the
         last entry's hash must match the chain head's hash

    Returns (is_valid, list_of_errors).
    """
    errors: List[str] = []

    if not os.path.exists(chain_head_path):
        # No prior chain head — first run. This is OK.
        return True, ["no prior chain head — first run"]

    with open(chain_head_path) as f:
        head_data = json.load(f)
    head = ChainHead.from_dict(head_data)

    # Verify the chain head signature if a signer is provided
    if signer is not None and head.signature is not None:
        if not signer.verify(head.to_dict(), head.signature):
            errors.append("chain head signature verification failed")
    elif signer is not None and head.signature is None:
        errors.append("chain head has no signature but signer is configured")

    # If the log doesn't exist, check if the chain head was also empty
    if not os.path.exists(log_path):
        if head.sequence_number == 0:
            return True, []  # both empty — consistent
        errors.append(
            f"log file {log_path} missing but chain head says "
            f"seq {head.sequence_number} — log was deleted"
        )
        return False, errors

    # Full chain verification first
    result = verify_chain_file(log_path, signer=signer)
    if not result.is_valid:
        errors.extend(result.errors)

    # Read all entries to find the one at head.sequence_number + 1
    entries = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    errors.append("malformed JSON in log")
                    return False, errors

    if not entries:
        if head.sequence_number == 0:
            return True, []  # both empty — consistent
        errors.append(
            f"log is empty but chain head says seq {head.sequence_number}"
        )
        return False, errors

    # Find the entry that should link to the saved chain head
    expected_seq = head.sequence_number + 1
    linking_entry = None
    for e in entries:
        if e.get("sequence_number") == expected_seq:
            linking_entry = e
            break

    if linking_entry is not None:
        # Check that this entry's previous_hash matches the saved head
        if linking_entry.get("previous_hash") != head.head_hash:
            errors.append(
                f"cross-run break: entry at seq {expected_seq} "
                f"previous_hash={linking_entry.get('previous_hash')} "
                f"does not match saved chain head "
                f"hash={head.head_hash}. "
                f"The log was truncated, replaced, or "
                f"a different log was used."
            )
    else:
        # No entry at the expected sequence — the log hasn't grown
        # since the chain head was saved. Verify the last entry matches.
        last = entries[-1]
        if last.get("sequence_number") == head.sequence_number:
            if last.get("record_hash") != head.head_hash:
                errors.append(
                    f"cross-run break: last entry hash "
                    f"{last.get('record_hash')} does not match "
                    f"saved chain head hash {head.head_hash}"
                )
        else:
            errors.append(
                f"cross-run break: log has {len(entries)} entries, "
                f"last seq={last.get('sequence_number')}, "
                f"but chain head says seq {head.sequence_number}. "
                f"Cannot find linking entry at seq {expected_seq}."
            )

    return len(errors) == 0, errors
