import http.server
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.agent import (agent_triage, extract_links, is_public_host, label_confidence,
                           resolve_redirects, same_site, uncertainty)

REF = {"domains": ["splonline.com.sa"], "approved_senders": ["SBL"]}


def fake_resolver(table):
    def resolver(url):
        chain = table[url]
        return {"url": url, "chain": chain, "final_host": chain[-1].split("/")[2], "status": 200, "error": None}
    return resolver


class Confidence(unittest.TestCase):
    def test_label_tokens_only(self):
        pieces = ['{"', 'label', '":"', 'sc', 'am', '","', 'reason', '":"x"}']
        probs = [0.99, 0.99, 0.99, 0.8, 0.5, 0.99, 0.99, 0.99]
        self.assertAlmostEqual(label_confidence(pieces, probs), 0.4)

    def test_missing_label(self):
        self.assertIsNone(label_confidence(["abc"], [0.9]))

    def test_uncertainty(self):
        self.assertEqual(uncertainty("invalid", 0.99), "invalid_output")
        self.assertEqual(uncertainty("scam", 0.5), "low_confidence")
        self.assertIsNone(uncertainty("scam", 0.9))
        self.assertIsNone(uncertainty("legitimate", None))


class Links(unittest.TestCase):
    def test_extract(self):
        text = "تفاصيل https://a.example/x. وأيضا hxxps://b[.]example و http://c.example/y،"
        self.assertEqual(extract_links(text), ["https://a.example/x", "http://c.example/y"])


class Guard(unittest.TestCase):
    def test_private_hosts_refused(self):
        def fake(host, port):
            return [(2, 1, 6, "", ({"internal": "10.0.0.5", "meta": "169.254.169.254",
                                    "local": "127.0.0.1", "public": "93.184.216.34"}[host], 0))]
        for host in ("internal", "meta", "local"):
            self.assertFalse(is_public_host(host, getaddrinfo=fake), host)
        self.assertTrue(is_public_host("public", getaddrinfo=fake))
        self.assertFalse(is_public_host(""))

    def test_bad_scheme_and_blocked(self):
        self.assertEqual(resolve_redirects("file:///etc/passwd")["error"], "bad_scheme")
        self.assertEqual(resolve_redirects("http://127.0.0.1/x")["error"], "blocked_host")
        self.assertEqual(resolve_redirects("http://localhost/x")["error"], "blocked_host")


class Redirects(unittest.TestCase):
    def test_chain_loop_and_limit(self):
        hops = {"http://a.example/": (302, "http://b.example/"), "http://b.example/": (200, None)}
        found = resolve_redirects("http://a.example/", request=lambda u, timeout: hops[u], public=lambda h: True)
        self.assertEqual((found["final_host"], found["error"], len(found["chain"])), ("b.example", None, 2))
        loop = {"http://a.example/": (302, "/b"), "http://a.example/b": (302, "/")}
        found = resolve_redirects("http://a.example/", request=lambda u, timeout: loop[u], public=lambda h: True)
        self.assertEqual(found["error"], "loop")
        endless = resolve_redirects("http://a.example/0", request=lambda u, timeout: (302, u + "0"),
                                    public=lambda h: True, max_hops=3)
        self.assertEqual(endless["error"], "too_many_redirects")

    def test_real_http_path_on_local_server(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                if self.path == "/go":
                    self.send_response(302)
                    self.send_header("Location", "/done")
                else:
                    self.send_response(200)
                self.end_headers()
            def log_message(self, *args):
                pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/go"
            found = resolve_redirects(url, public=lambda h: True)
            self.assertIsNone(found["error"])
            self.assertEqual(found["chain"][-1], url.replace("/go", "/done"))
        finally:
            server.shutdown()
            server.server_close()


class Agent(unittest.TestCase):
    link = "https://short.example/x"
    text = "شحنتك جاهزة للاستلام. التفاصيل عبر " + link

    def test_confident_model_no_action(self):
        out = agent_triage(self.text, "legitimate", "ok", reference=REF, confidence=0.95, network=True,
                           resolver=fake_resolver({}))
        self.assertFalse(out["agent"]["triggered"])

    def test_low_confidence_off_domain_redirect(self):
        resolver = fake_resolver({self.link: [self.link, "https://evil.example/login"]})
        out = agent_triage(self.text, "legitimate", "ok", reference=REF, confidence=0.4, network=True, resolver=resolver)
        self.assertTrue(out["agent"]["triggered"])
        self.assertEqual(out["label"], "review")
        out = agent_triage(self.text, "scam", "x", reference=REF, confidence=0.4, network=True, resolver=resolver)
        self.assertEqual(out["label"], "scam")

    def test_official_redirect_keeps_model_label(self):
        resolver = fake_resolver({self.link: [self.link, "https://splonline.com.sa/track"]})
        out = agent_triage(self.text, "legitimate", "ok", reference=REF, confidence=0.4, network=True, resolver=resolver)
        self.assertEqual(out["agent"]["actions"][0]["result"], "official")
        self.assertNotEqual(out["label"], "scam")

    def test_invalid_output_triggers(self):
        out = agent_triage("لا رابط هنا.", "invalid", "", confidence=None)
        self.assertTrue(out["agent"]["triggered"])
        self.assertEqual(out["agent"]["why"], "invalid_output")

    def test_network_off_skips(self):
        out = agent_triage(self.text, "legitimate", "ok", reference=REF, confidence=0.4, network=False)
        self.assertEqual(out["agent"]["actions"][0]["result"], "skipped")

    def test_same_site_redirect_without_reference_is_not_flagged(self):
        link = "http://short.example/x"
        same = fake_resolver({link: [link, "https://www.short.example/x"]})
        out = agent_triage("تفاصيل " + link, "legitimate", "ok", confidence=0.4, network=True, resolver=same)
        self.assertEqual(out["agent"]["actions"][0]["result"], "unverified")
        other = fake_resolver({link: [link, "https://evil.example/x"]})
        out = agent_triage("تفاصيل " + link, "legitimate", "ok", confidence=0.4, network=True, resolver=other)
        self.assertEqual(out["agent"]["actions"][0]["result"], "cross_domain")
        self.assertEqual(out["label"], "review")

    def test_same_site(self):
        self.assertTrue(same_site("www.a.example", "a.example"))
        self.assertTrue(same_site("m.a.example", "a.example"))
        self.assertFalse(same_site("a.example", "b.example"))

    def test_explicit_evidence_not_overridden(self):
        out = agent_triage("أرسل كلمة المرور في الرد.", "legitimate", "", confidence=0.1, network=True,
                           resolver=fake_resolver({}))
        self.assertEqual(out["label"], "scam")
        self.assertEqual(out["agent"]["why"], "explicit_evidence")


if __name__ == "__main__":
    unittest.main()
