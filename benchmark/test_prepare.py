"""Run offline with python -I -B -S test_prepare.py."""
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare  # noqa: E402
import providers  # noqa: E402


class Preparation(unittest.TestCase):
    def test_coverage(self):
        roster = prepare.rows(prepare.HERE / "tablets.csv")
        replies = prepare.rows(prepare.HERE / "response_files.csv")
        older = prepare.rows(prepare.HERE / "cdli_revisions.csv")
        self.assertEqual((len(roster), len(replies), len(older)), (2629, 2072, 546))
        self.assertTrue(replies.keys().isdisjoint(older))
        self.assertEqual(len(roster.keys() - replies.keys() - older.keys()), 11)
        self.assertEqual(prepare.rows(prepare.HERE / "credits.csv").keys(), roster.keys())
        self.assertTrue(prepare.STARTER <= replies.keys())
        selected = prepare.select(roster, False, ["oa", "mb"])
        self.assertEqual(selected, {k for k, v in roster.items() if v["code"] in ("oa", "mb")})
        with self.assertRaises(ValueError):
            prepare.select(roster, False, ["invalid"])

    def test_missing_inputs_and_wrong_bytes_are_reported_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "photos").mkdir()
            (root / "photos" / "P116040.jpg").write_bytes(b"wrong")
            out = root / "trial"
            with patch.object(sys, "argv", ["prepare", "--starter", "--cache", str(root), "--out", str(out)]):
                with patch.object(providers.Client, "get", side_effect=AssertionError):
                    self.assertEqual(prepare.main(), 1)
            report = prepare.rows(out / "report.csv")
            self.assertEqual(report.keys(), prepare.STARTER)
            self.assertTrue(all(r["ready"] == "no" for r in report.values()))
            self.assertNotIn("missing", report["P116040"]["photo"])
            self.assertFalse((out / "references.json").exists())
            with self.assertRaises(ValueError):
                from read_verified import batches
                list(batches(out / "inventory.csv", None))

    def test_verified_local_file_never_requests_network(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cached.json"
            path.write_bytes(b"{}")
            client = Mock()
            self.assertEqual(prepare.obtain(path, client, "unused", 10), path)
            client.get.assert_not_called()

    def test_older_source_must_match_revision_and_object(self):
        data = [{"id": 15, "artifact_id": 7, "atf": "x"}]
        url = "https://cdli.earth/inscriptions/15.json"
        self.assertEqual(prepare.archived_cdli("P000007", data, url), "x")
        for bad in ({"id": 16}, {"artifact_id": 8}):
            with self.assertRaises(ValueError):
                prepare.archived_cdli("P000007", data[0] | bad, url)

    def test_bounded_backoff_and_retry_after(self):
        client = providers.Client()
        url = "https://cdli.earth/inscriptions/1.json"
        client.opener = Mock()
        client.opener.open.side_effect = [
            HTTPError(url, 429, "busy", {"Retry-After": "180"}, None) for _ in range(3)
        ]
        with patch.object(providers.time, "monotonic", return_value=0), patch.object(providers.time, "sleep") as wait:
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "paused"):
                    client.get(url, 10)
        self.assertEqual(client.opener.open.call_count, 3)
        self.assertEqual([c.args[0] for c in wait.call_args_list], [180, 240])

    def test_interrupted_response_retries_before_caching(self):
        def response(body):
            sock = Mock()
            sock.makefile.return_value = BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n" + body)
            reply = HTTPResponse(sock)
            reply.begin()
            return reply

        client = providers.Client()
        client.opener = Mock()
        client.opener.open.side_effect = [response(b"a"), response(b"abcd")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(providers.time, "monotonic", return_value=0), (
            patch.object(providers.time, "sleep")
        ) as wait:
            target = Path(tmp) / "photo.jpg"
            url = "https://cdli.earth/dl/photo/P116040.jpg"
            self.assertEqual(prepare.obtain(target, client, url, 10).read_bytes(), b"abcd")
            wait.assert_called_once_with(120)
            self.assertEqual(prepare.obtain(target, client, url, 10), target)
            self.assertEqual(client.opener.open.call_count, 2)

    def test_delays_and_pauses_are_per_host(self):
        client = providers.Client()
        client.opener = Mock()
        cdli, ebl = "https://cdli.earth/a", "https://www.ebl.lmu.de/b"
        busy = HTTPError(cdli, 429, "busy", {"Retry-After": "600"}, None)
        with patch.object(providers.time, "monotonic", return_value=0), patch.object(providers.time, "sleep") as wait:
            client.opener.open.side_effect = [busy, HTTPError(ebl, 404, "absent", {}, None),
                                              HTTPError(ebl, 404, "absent", {}, None)]
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "later"):
                    client.get(cdli, 10)
                with self.assertRaisesRegex(ValueError, "404"):
                    client.get(ebl, 10)
        wait.assert_called_once_with(10)
        self.assertEqual(client.opener.open.call_count, 3)

    def test_other_origins_are_never_requested(self):
        client = providers.Client()
        client.opener = Mock()
        url = "https://www.ebl.lmu.de/api/fragments/example"
        client.opener.open.side_effect = HTTPError(url, 302, "redirect", {"Location": "https://example.org/"}, None)
        with self.assertRaisesRegex(ValueError, "unapproved"):
            client.get(url, 10)
        self.assertEqual(client.opener.open.call_count, 1)


if __name__ == "__main__":
    unittest.main()
