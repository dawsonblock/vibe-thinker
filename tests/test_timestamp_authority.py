"""Tests for the RFC 3161 timestamp authority module (D4).

Tests the TSA request building, timestamping flow (mocked), and
verification logic without hitting a real TSA.
"""

import hashlib
import json
import os
import sys
from unittest.mock import MagicMock, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))

from timestamp_authority import (  # noqa: E402
    TimestampResult,
    _build_tsr_request,
    timestamp_data,
    timestamp_chain_head,
    verify_timestamp,
)


class TestTsrRequestBuilding:
    """RFC 3161 TimeStampReq DER encoding."""

    def test_build_request_returns_valid_der(self):
        """The request should be valid DER (starts with SEQUENCE tag)."""
        data = b'{"test": "data"}'
        req = _build_tsr_request(data)
        assert req[0] == 0x30  # SEQUENCE tag
        assert len(req) > 20  # not empty

    def test_build_request_contains_sha256_hash(self):
        """The request should contain the SHA-256 hash of the data."""
        data = b'{"test": "data"}'
        req = _build_tsr_request(data)
        expected_hash = hashlib.sha256(data).digest()
        assert expected_hash in req

    def test_build_request_has_version_1(self):
        """The request should have version=1 (INTEGER 1)."""
        data = b"test"
        req = _build_tsr_request(data)
        # version is the first field: 02 01 01 (INTEGER, length 1, value 1)
        assert bytes([0x02, 0x01, 0x01]) in req

    def test_build_request_has_cert_req_true(self):
        """The request should have certReq=true (so TSA includes its cert)."""
        data = b"test"
        req = _build_tsr_request(data)
        # certReq: A2 03 01 01 FF
        assert bytes([0xA2, 0x03, 0x01, 0x01, 0xFF]) in req

    def test_different_data_produces_different_requests(self):
        """Different data should produce different requests."""
        req1 = _build_tsr_request(b"data1")
        req2 = _build_tsr_request(b"data2")
        assert req1 != req2


class TestTimestampData:
    """timestamp_data() with mocked HTTP."""

    def test_no_tsa_url_returns_error(self):
        """Without a TSA URL, should return failure."""
        with patch.dict(os.environ, {}, clear=True):
            result = timestamp_data(b"test")
        assert not result.success
        assert "No TSA URL" in result.error

    def test_uses_env_var(self):
        """Should use RFSN_TSA_URL from environment."""
        with patch.dict(
            os.environ,
            {"RFSN_TSA_URL": "http://tsa.example.com"},
            clear=True,
        ):
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_resp = MagicMock()
                mock_resp.status = 200
                mock_resp.headers = {
                    "Content-Type": "application/timestamp-reply",
                }
                mock_resp.read.return_value = b"fake_tsr_bytes"
                mock_resp.__enter__ = MagicMock(return_value=mock_resp)
                mock_resp.__exit__ = MagicMock(return_value=False)
                mock_urlopen.return_value = mock_resp

                result = timestamp_data(b"test")
                assert result.success
                assert result.tsr_bytes == b"fake_tsr_bytes"
                assert result.tsa_url == "http://tsa.example.com"

    def test_http_error_returns_failure(self):
        """HTTP errors should be caught and returned as failure."""
        with patch.dict(
            os.environ,
            {"RFSN_TSA_URL": "http://tsa.example.com"},
            clear=True,
        ):
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.side_effect = Exception(
                    "Connection refused")
                result = timestamp_data(b"test")
                assert not result.success
                assert "Connection refused" in result.error

    def test_wrong_content_type_returns_failure(self):
        """Non-timestamp-reply Content-Type should fail."""
        with patch.dict(
            os.environ,
            {"RFSN_TSA_URL": "http://tsa.example.com"},
            clear=True,
        ):
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_resp = MagicMock()
                mock_resp.status = 200
                mock_resp.headers = {"Content-Type": "text/html"}
                mock_resp.read.return_value = b"<html>error</html>"
                mock_resp.__enter__ = MagicMock(return_value=mock_resp)
                mock_resp.__exit__ = MagicMock(return_value=False)
                mock_urlopen.return_value = mock_resp

                result = timestamp_data(b"test")
                assert not result.success
                assert "Content-Type" in result.error


class TestTimestampChainHead:
    """timestamp_chain_head() file I/O."""

    def test_missing_chain_head_returns_error(self, tmp_path):
        result = timestamp_chain_head(str(tmp_path / "nonexistent.json"))
        assert not result.success
        assert "not found" in result.error

    def test_saves_tsr_file(self, tmp_path):
        """On success, the .tsr file should be saved."""
        chain_head_path = str(tmp_path / "chain_head.json")
        with open(chain_head_path, "w") as f:
            json.dump({"head_hash": "sha256:abc", "sequence_number": 1}, f)

        with patch("timestamp_authority.timestamp_data") as mock_ts:
            mock_ts.return_value = TimestampResult(
                success=True,
                tsr_bytes=b"fake_tsr",
                tsa_url="http://tsa.example.com",
            )
            result = timestamp_chain_head(chain_head_path)

        assert result.success
        tsr_path = chain_head_path + ".tsr"
        assert os.path.exists(tsr_path)
        with open(tsr_path, "rb") as f:
            assert f.read() == b"fake_tsr"

    def test_custom_output_path(self, tmp_path):
        """Should save to the custom output path if provided."""
        chain_head_path = str(tmp_path / "chain_head.json")
        output_path = str(tmp_path / "custom.tsr")
        with open(chain_head_path, "w") as f:
            json.dump({"head_hash": "sha256:abc"}, f)

        with patch("timestamp_authority.timestamp_data") as mock_ts:
            mock_ts.return_value = TimestampResult(
                success=True,
                tsr_bytes=b"tsr",
                tsa_url="http://tsa.example.com",
            )
            timestamp_chain_head(chain_head_path, output_path=output_path)

        assert os.path.exists(output_path)


class TestVerifyTimestamp:
    """verify_timestamp() checks."""

    def test_missing_chain_head(self, tmp_path):
        is_valid, msg = verify_timestamp(
            str(tmp_path / "no.json"),
            str(tmp_path / "no.tsr"),
        )
        assert not is_valid
        assert "not found" in msg

    def test_missing_tsr(self, tmp_path):
        chain_head = str(tmp_path / "chain_head.json")
        with open(chain_head, "w") as f:
            json.dump({"test": True}, f)
        is_valid, msg = verify_timestamp(
            chain_head,
            str(tmp_path / "no.tsr"),
        )
        assert not is_valid
        assert "not found" in msg

    def test_hash_mismatch_detected(self, tmp_path):
        """A TSR that doesn't contain the chain head hash should fail."""
        chain_head = str(tmp_path / "chain_head.json")
        tsr_path = str(tmp_path / "chain_head.tsr")
        with open(chain_head, "w") as f:
            json.dump({"head_hash": "sha256:abc"}, f)
        with open(tsr_path, "wb") as f:
            f.write(b"this does not contain the hash")

        is_valid, msg = verify_timestamp(chain_head, tsr_path)
        assert not is_valid
        assert "Hash mismatch" in msg

    def test_hash_match_passes(self, tmp_path):
        """A TSR that contains the chain head hash should pass."""
        chain_head = str(tmp_path / "chain_head.json")
        tsr_path = str(tmp_path / "chain_head.tsr")
        with open(chain_head, "w") as f:
            f.write('{"head_hash": "sha256:abc"}')
        with open(chain_head, "rb") as f:
            data = f.read()
        expected_hash = hashlib.sha256(data).digest()

        # Build a fake TSR that contains the hash
        with open(tsr_path, "wb") as f:
            f.write(b"\x30\x10" + expected_hash + b"\x00\x00")

        is_valid, msg = verify_timestamp(chain_head, tsr_path)
        assert is_valid
        assert "hash matches" in msg
