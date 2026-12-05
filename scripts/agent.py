"""Double-check step for uncertain messages.

The model is run first. When its output is invalid or its confidence is low, this
step takes an action: it resolves the redirect chain of each link with a restricted
HTTP client and compares the final host with the official domains of the named
organisation. Explicit text evidence from the verifier is never overridden.

Restrictions of the client: only http/https, HEAD (GET without reading the body if
HEAD is refused), no cookies, no JavaScript, no page rendering, at most 5 hops, a
5-second timeout, and hosts that resolve to private, loopback, link-local or other
non-public addresses are refused. This limits risk but is not a full sandbox; for
real isolation run the app inside a container without access to the local network.
"""
import http.client
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlsplit

if __package__:
    from .verify_saudi_sms import cautious_triage
else:
    from verify_saudi_sms import cautious_triage

LINK = re.compile(r"https?://[^\s<>\"'،؛]+", re.I)
MAX_HOPS = 5
MAX_LINKS = 3
TIMEOUT = 5
DEFAULT_THRESHOLD = 0.75


def extract_links(text):
    """Return unique real http(s) links. Defanged links such as hxxps:// are skipped."""
    links = []
    for match in LINK.finditer(text):
        link = match.group().rstrip(".,)]!?؟")
        if link not in links:
            links.append(link)
    return links[:MAX_LINKS]


def is_public_host(host, getaddrinfo=socket.getaddrinfo):
    """True only if every address the host resolves to is a public address."""
    if not host:
        return False
    try:
        addresses = {item[4][0] for item in getaddrinfo(host, None)}
    except OSError:
        return False
    if not addresses:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            return False
    return True


def _request(url, timeout=TIMEOUT):
    parts = urlsplit(url)
    connection_class = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
    headers = {"User-Agent": "saudi-sms-triage/1.0", "Accept": "*/*"}
    for method in ("HEAD", "GET"):
        connection = connection_class(parts.hostname, parts.port, timeout=timeout)
        try:
            connection.request(method, path, headers=headers)
            response = connection.getresponse()
            status, location = response.status, response.getheader("Location")
        finally:
            connection.close()  # the body is never read
        if status not in (405, 501):
            break
    return status, location


def resolve_redirects(url, *, max_hops=MAX_HOPS, timeout=TIMEOUT, request=_request, public=is_public_host):
    """Follow redirects by hand, checking every hop. Returns the chain and the final host."""
    chain, seen = [url], {url}
    status = None
    for _ in range(max_hops + 1):
        parts = urlsplit(chain[-1])
        if parts.scheme not in ("http", "https"):
            return _result(url, chain, status, "bad_scheme")
        if not public(parts.hostname):
            return _result(url, chain, status, "blocked_host")
        try:
            status, location = request(chain[-1], timeout=timeout)
        except (OSError, http.client.HTTPException):
            return _result(url, chain, None, "network")
        if status not in (301, 302, 303, 307, 308) or not location:
            return _result(url, chain, status, None)
        target = urljoin(chain[-1], location)
        if target in seen:
            return _result(url, chain, status, "loop")
        chain.append(target)
        seen.add(target)
    return _result(url, chain, status, "too_many_redirects")


def _result(url, chain, status, error):
    host = (urlsplit(chain[-1]).hostname or "").rstrip(".").lower()
    return {"url": url, "chain": chain, "final_host": host, "status": status, "error": error}


def same_site(first, second):
    """True when two hosts are the same site apart from a www. prefix or a subdomain."""
    first, second = (h.lower().removeprefix("www.") for h in (first, second))
    return first == second or first.endswith("." + second) or second.endswith("." + first)


def host_matches(host, domains):
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def label_confidence(pieces, probabilities):
    """Probability the model gave to its own label word.

    pieces: decoded text of each generated token. probabilities: the probability of
    each chosen token. Returns None when no label value is found in the output.
    """
    text = "".join(pieces)
    match = re.search(r'"label"\s*:\s*"(scam|legitimate)', text)
    if not match:
        return None
    start, end = match.start(1), match.end(1)
    position, confidence, found = 0, 1.0, False
    for piece, probability in zip(pieces, probabilities):
        piece_start, piece_end = position, position + len(piece)
        position = piece_end
        if piece_end > start and piece_start < end:
            confidence *= probability
            found = True
    return confidence if found else None


def uncertainty(model_label, confidence, threshold=DEFAULT_THRESHOLD):
    if model_label not in ("scam", "legitimate"):
        return "invalid_output"
    if confidence is not None and confidence < threshold:
        return "low_confidence"
    return None


def agent_triage(text, model_label, model_reason="", *, reference=None, sender="",
                 confidence=None, threshold=DEFAULT_THRESHOLD, network=False, resolver=resolve_redirects):
    """Verifier decision first; when the model is unsure, add a link double-check."""
    base = cautious_triage(text, model_label, model_reason, reference=reference, sender=sender)
    if base["label"] == "scam" and base["evidence_strength"] == "قوية":
        return {**base, "agent": {"triggered": False, "why": "explicit_evidence", "actions": []}}
    why = uncertainty(model_label, confidence, threshold)
    if why is None:
        return {**base, "agent": {"triggered": False, "why": None, "actions": []}}

    domains = (reference or {}).get("domains", ())
    actions, flagged = [], False
    links = extract_links(text)
    if not links:
        actions.append({"tool": "link_check", "result": "no_link", "note": "لا يوجد رابط للفحص."})
    for link in links:
        if not network:
            actions.append({"tool": "link_check", "url": link, "result": "skipped",
                            "note": "فحص الرابط متوقف في هذا الجهاز."})
            continue
        found = resolver(link)
        host = found["final_host"]
        if found["error"]:
            result, note = "error:" + found["error"], "تعذّر تتبع الرابط (" + found["error"] + ")."
        elif domains:
            if host_matches(host, domains):
                result, note = "official", f"الرابط ينتهي عند {host} وهو يطابق مرجع الجهة."
            else:
                result, note, flagged = "off_domain", f"الرابط ينتهي عند {host} وهو لا يطابق مرجع الجهة.", True
        elif len(found["chain"]) > 1 and not same_site(host, urlsplit(link).hostname or ""):
            result, note, flagged = "cross_domain", f"الرابط يحوّل إلى {host}.", True
        else:
            result, note = "unverified", "لا يوجد مرجع نطاقات للجهة لمقارنة الرابط."
        actions.append({"tool": "link_check", "url": link, "chain": found["chain"],
                        "final_host": host, "result": result, "note": note})

    agent = {"triggered": True, "why": why, "actions": actions}
    if flagged:
        reason = next(a["note"] for a in actions if a["result"] in ("off_domain", "cross_domain"))
        label = "scam" if model_label == "scam" else "review"
        strength = "متوسطة" if label == "scam" else "محدودة"
        return {**base, "label": label, "reason": reason, "evidence_strength": strength, "agent": agent}
    return {**base, "agent": agent}
