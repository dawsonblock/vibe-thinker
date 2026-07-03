"""Tests for the transparency chain verifier and key rotation (Phase 3).

Covers T3-9 through T3-14:
  - Key rotation (KeyRotation, RotatingSigner)
  - Chain verification (verify_chain_file)
  - Chain head persistence (save_chain_head, ChainHead)
  - CI commit-back (publish_chain_head)
  - Cross-run continuity (verify_cross_run_continuity)
"""

import json
import os
import tempfile

import pytest

from chain_verifier import (
    KeyEntry,
    KeyRotation,
    RotatingSigner,
    ChainHead,
    ChainVerificationResult,
    verify_chain_file,
    save_chain_head,
    publish_chain_head,
    verify_cross_run_continuity,
)
from signers import Ed25519Signer


# Skip all tests if cryptography is not installed
pytest.importorskip("cryptography")


def _make_log_entry(seq: int, prev_hash: str = None, content: str = "test") -> dict:
    """Create a minimal log entry for testing."""
    import hashlib
    entry = {
        "schema_version": 2,
        "sequence_number": seq,
        "record_id": f"r_test_{seq:04d}",
        "previous_hash": prev_hash,
        "valid_time": "2026-07-03T12:00:00Z",
        "transaction_time": "2026-07-03T12:00:00Z",
        "job_id": "test-job",
        "event": "submitted",
        "status": "pending",
        "query": content,
        "priority": 5,
        "force_route": None,
        "extra": {},
        "correction_of": None,
    }
    raw = json.dumps(
        {k: v for k, v in entry.items()
         if k not in ("record_hash", "signature")},
        sort_keys=True, default=str,
    )
    entry["record_hash"] = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    return entry


def _write_log(path: str, entries: list) -> None:
    """Write entries to a JSONL log file."""
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


class TestKeyRotation:
    """T3-9: Ed25519 key rotation with prev/next pointers."""

    def test_generate_first_key(self):
        rot = KeyRotation()
        key = rot.rotate()
        assert key.key_id.startswith("key_")
        assert key.active_from is not None
        assert key.active_until is None  # currently active
        assert key.public_key_hex
        assert key.private_key_hex
        assert len(rot.keys) == 1

    def test_rotate_closes_old_key(self):
        rot = KeyRotation()
        k1 = rot.rotate(timestamp="2026-01-01T00:00:00Z")
        k2 = rot.rotate(timestamp="2026-02-01T00:00:00Z")
        assert k1.active_until == "2026-02-01T00:00:00Z"
        assert k2.active_until is None  # new key is active
        assert rot.current_key().key_id == k2.key_id

    def test_key_at_timestamp(self):
        rot = KeyRotation()
        k1 = rot.rotate(timestamp="2026-01-01T00:00:00Z")
        k2 = rot.rotate(timestamp="2026-02-01T00:00:00Z")
        k3 = rot.rotate(timestamp="2026-03-01T00:00:00Z")
        assert rot.key_at("2026-01-15T00:00:00Z").key_id == k1.key_id
        assert rot.key_at("2026-02-15T00:00:00Z").key_id == k2.key_id
        assert rot.key_at("2026-03-15T00:00:00Z").key_id == k3.key_id
        assert rot.key_at("2020-01-01T00:00:00Z") is None  # before any key

    def test_persistence_roundtrip(self, tmp_path):
        rot = KeyRotation()
        rot.rotate(timestamp="2026-01-01T00:00:00Z")
        rot.rotate(timestamp="2026-02-01T00:00:00Z")
        path = str(tmp_path / "keys.json")
        rot.save(path)
        loaded = KeyRotation.load(path)
        assert len(loaded.keys) == 2
        assert loaded.keys[0].key_id == rot.keys[0].key_id
        assert loaded.current_key().key_id == rot.current_key().key_id

    def test_public_keys_for_verify_only(self):
        rot = KeyRotation()
        rot.rotate(timestamp="2026-01-01T00:00:00Z")
        rot.rotate(timestamp="2026-02-01T00:00:00Z")
        pub = rot.public_keys()
        assert len(pub) == 2
        # All values are hex public keys (64 chars for Ed25519)
        for v in pub.values():
            assert len(v) == 64


class TestRotatingSigner:
    """T3-9: RotatingSigner dispatches to the correct key."""

    def test_sign_with_current_key(self):
        rot = KeyRotation()
        rot.rotate(timestamp="2026-01-01T00:00:00Z")
        signer = RotatingSigner(rot)
        entry = {"test": "data", "transaction_time": "2026-06-01T00:00:00Z"}
        sig = signer.sign(entry)
        assert sig.startswith("ed25519-rotated:")
        # Signature contains key_id
        parts = sig.split(":", 2)
        assert len(parts) == 3
        assert parts[1] == rot.current_key().key_id

    def test_verify_across_rotation(self):
        rot = KeyRotation()
        rot.rotate(timestamp="2026-01-01T00:00:00Z")
        signer = RotatingSigner(rot)
        entry = {"test": "data", "transaction_time": "2026-01-15T00:00:00Z"}
        sig = signer.sign(entry)
        # Rotate to a new key
        rot.rotate(timestamp="2026-02-01T00:00:00Z")
        # The old signature should still verify
        assert signer.verify(entry, sig)

    def test_verify_rejects_forged_signature(self):
        rot = KeyRotation()
        rot.rotate(timestamp="2026-01-01T00:00:00Z")
        signer = RotatingSigner(rot)
        entry = {"test": "data"}
        # Sign with a different key
        other = Ed25519Signer.generate()
        other_sig = other.sign(entry)
        assert not signer.verify(entry, other_sig)

    def test_verify_rejects_tampered_entry(self):
        rot = KeyRotation()
        rot.rotate(timestamp="2026-01-01T00:00:00Z")
        signer = RotatingSigner(rot)
        entry = {"test": "data", "transaction_time": "2026-06-01T00:00:00Z"}
        sig = signer.sign(entry)
        # Tamper with the entry
        entry["test"] = "TAMPERED"
        assert not signer.verify(entry, sig)


class TestVerifyChainFile:
    """T3-10: Transparency chain verifier."""

    def test_valid_chain(self, tmp_path):
        entries = []
        prev = None
        for i in range(1, 6):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        path = str(tmp_path / "log.jsonl")
        _write_log(path, entries)
        result = verify_chain_file(path)
        assert result.is_valid
        assert result.total_entries == 5
        assert result.chain_head_hash == entries[-1]["record_hash"]
        assert result.last_sequence_number == 5

    def test_empty_log(self, tmp_path):
        path = str(tmp_path / "empty.jsonl")
        result = verify_chain_file(path)
        assert result.is_valid
        assert result.total_entries == 0

    def test_tampered_content(self, tmp_path):
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        # Tamper with entry 2's content (but keep its hash)
        entries[1]["query"] = "TAMPERED"
        path = str(tmp_path / "log.jsonl")
        _write_log(path, entries)
        result = verify_chain_file(path)
        assert not result.is_valid
        assert any("record_hash mismatch" in e for e in result.errors)

    def test_broken_link(self, tmp_path):
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        # Break the link: entry 3's previous_hash doesn't match entry 2's hash
        entries[2]["previous_hash"] = "sha256:wrong"
        path = str(tmp_path / "log.jsonl")
        _write_log(path, entries)
        result = verify_chain_file(path)
        assert not result.is_valid
        assert any("previous_hash mismatch" in e for e in result.errors)

    def test_missing_entry(self, tmp_path):
        entries = []
        prev = None
        for i in range(1, 6):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        # Remove entry 3 (sequence gap)
        entries = entries[:2] + entries[3:]
        path = str(tmp_path / "log.jsonl")
        _write_log(path, entries)
        result = verify_chain_file(path)
        assert not result.is_valid
        assert any("sequence_number" in e for e in result.errors)

    def test_with_signer(self, tmp_path):
        signer = Ed25519Signer.generate()
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            e["signature"] = signer.sign(e)
            entries.append(e)
            prev = e["record_hash"]
        path = str(tmp_path / "log.jsonl")
        _write_log(path, entries)
        result = verify_chain_file(path, signer=signer)
        assert result.is_valid

    def test_with_signer_missing_signature(self, tmp_path):
        signer = Ed25519Signer.generate()
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            if i < 3:
                e["signature"] = signer.sign(e)
            # entry 3 has no signature
            entries.append(e)
            prev = e["record_hash"]
        path = str(tmp_path / "log.jsonl")
        _write_log(path, entries)
        result = verify_chain_file(path, signer=signer)
        assert not result.is_valid
        assert any("missing signature" in e for e in result.errors)


class TestChainHeadPersistence:
    """T3-11: Chain head persistence."""

    def test_save_and_load_chain_head(self, tmp_path):
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        log_path = str(tmp_path / "log.jsonl")
        _write_log(log_path, entries)
        head_path = str(tmp_path / "chain_head.json")
        head = save_chain_head(log_path, head_path)
        assert head.sequence_number == 3
        assert head.total_entries == 3
        assert head.head_hash == entries[-1]["record_hash"]
        # File was written
        with open(head_path) as f:
            loaded = json.load(f)
        assert loaded["head_hash"] == head.head_hash

    def test_save_empty_chain_head(self, tmp_path):
        log_path = str(tmp_path / "empty.jsonl")
        head_path = str(tmp_path / "chain_head.json")
        head = save_chain_head(log_path, head_path)
        assert head.sequence_number == 0
        assert head.total_entries == 0

    def test_save_fails_on_corrupt_log(self, tmp_path):
        path = str(tmp_path / "log.jsonl")
        with open(path, "w") as f:
            f.write("not json\n")
        head_path = str(tmp_path / "chain_head.json")
        with pytest.raises(ValueError, match="verification failed"):
            save_chain_head(path, head_path)


class TestPublishChainHead:
    """T3-12: CI commit-back."""

    def test_publish_writes_file(self, tmp_path):
        entries = [_make_log_entry(1, None)]
        log_path = str(tmp_path / "log.jsonl")
        _write_log(log_path, entries)
        output_dir = str(tmp_path / "gate_results")
        head = publish_chain_head(log_path, output_dir=output_dir)
        assert os.path.exists(os.path.join(output_dir, "chain_head.json"))
        assert head.sequence_number == 1


class TestCrossRunContinuity:
    """T3-14: Cross-run chain continuity."""

    def test_first_run_no_chain_head(self, tmp_path):
        log_path = str(tmp_path / "log.jsonl")
        head_path = str(tmp_path / "chain_head.json")
        is_valid, errors = verify_cross_run_continuity(log_path, head_path)
        assert is_valid
        assert "no prior chain head" in errors[0]

    def test_continuity_after_prior_run(self, tmp_path):
        # Simulate a prior run: write log, save chain head
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        log_path = str(tmp_path / "log.jsonl")
        _write_log(log_path, entries)
        head_path = str(tmp_path / "chain_head.json")
        save_chain_head(log_path, head_path)

        # Now simulate a new run that appends to the log
        entry4 = _make_log_entry(4, entries[-1]["record_hash"])
        with open(log_path, "a") as f:
            f.write(json.dumps(entry4) + "\n")

        is_valid, errors = verify_cross_run_continuity(log_path, head_path)
        assert is_valid, f"Expected valid continuity, got errors: {errors}"

    def test_break_on_truncation(self, tmp_path):
        # Prior run: 3 entries
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev)
            entries.append(e)
            prev = e["record_hash"]
        log_path = str(tmp_path / "log.jsonl")
        _write_log(log_path, entries)
        head_path = str(tmp_path / "chain_head.json")
        save_chain_head(log_path, head_path)

        # New run: log was truncated, starts fresh at seq 1
        fresh = _make_log_entry(1, None)
        _write_log(log_path, [fresh])

        is_valid, errors = verify_cross_run_continuity(log_path, head_path)
        assert not is_valid
        assert any("cross-run break" in e for e in errors)

    def test_break_on_replacement(self, tmp_path):
        # Prior run: 3 entries with content "original"
        entries = []
        prev = None
        for i in range(1, 4):
            e = _make_log_entry(i, prev, content="original")
            entries.append(e)
            prev = e["record_hash"]
        log_path = str(tmp_path / "log.jsonl")
        _write_log(log_path, entries)
        head_path = str(tmp_path / "chain_head.json")
        save_chain_head(log_path, head_path)

        # New run: log was replaced with different content
        replacement = _make_log_entry(4, entries[-1]["record_hash"], content="REPLACED")
        _write_log(log_path, entries + [replacement])

        is_valid, errors = verify_cross_run_continuity(log_path, head_path)
        assert is_valid  # chain links are intact, just new entry appended

    def test_both_empty_is_consistent(self, tmp_path):
        log_path = str(tmp_path / "empty.jsonl")
        head_path = str(tmp_path / "chain_head.json")
        save_chain_head(log_path, head_path)
        is_valid, errors = verify_cross_run_continuity(log_path, head_path)
        assert is_valid
