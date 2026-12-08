"""Busy ML responses retain their retry hint through both HTTP gateways."""

import unittest

from lib.api.http import forwarded_headers


class ForwardedHeadersTests(unittest.TestCase):
    def test_retry_after_is_forwarded_without_hop_by_hop_headers(self):
        self.assertEqual(forwarded_headers({
            "content-type": "application/json", "retry-after": "1",
            "connection": "keep-alive", "server": "upstream",
        }), {"content-type": "application/json", "retry-after": "1"})


if __name__ == "__main__":
    unittest.main()
