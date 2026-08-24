import hashlib
import json
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_SAFE_INT = 9007199254740991

NODES = ["verify_data", "prepare", "train", "evaluate", "register", "publish"]
PARENT = {
    "verify_data": None,
    "prepare": "verify_data",
    "train": "prepare",
    "evaluate": "train",
    "register": "evaluate",
    "publish": "register",
}

# (field_name, type) where type is "input" (direct request input) or "artifact" (parent's bound artifact)
DEP_SPEC = {
    "verify_data": [("generation", "input"), ("checksum", "input")],
    "prepare": [("canonicalData", "input"), ("prepareCode", "input"), ("prepareConfig", "input")],
    "train": [("prepareArtifact", "artifact"), ("trainCode", "input"), ("trainConfig", "input"), ("runtime", "input")],
    "evaluate": [("trainArtifact", "artifact"), ("canonicalData", "input"), ("evaluateCode", "input"), ("evaluateConfig", "input")],
    "register": [("evaluateArtifact", "artifact"), ("schemaDigest", "input")],
    "publish": [("registerArtifact", "artifact"), ("publishConfig", "input")],
}

REQUIRED_INPUT_FIELDS = [
    "generation", "checksum", "canonicalData", "prepareCode", "prepareConfig",
    "trainCode", "trainConfig", "runtime", "evaluateCode", "evaluateConfig",
    "schemaDigest", "publishConfig",
]

REQUIRED_EVENT_FIELDS = {
    "eventId", "revision", "node", "attempt", "status", "key", "artifactDigest", "receiptId"
}
VALID_STATUSES = {"started", "succeeded", "retryable_failed", "terminal_failed"}
VALID_NODES = set(NODES)

sessions = {}
lock = Lock()


def is_pos_safe_int(x):
    return isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= MAX_SAFE_INT


def is_nonempty_str(x):
    return isinstance(x, str) and x != ""


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(values):
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def err(code):
    return JSONResponse(status_code=409, content={"error": code})


def validate_event_structure(ev):
    if not isinstance(ev, dict):
        return False
    if set(ev.keys()) != REQUIRED_EVENT_FIELDS:
        return False
    if not is_nonempty_str(ev["eventId"]):
        return False
    if not is_pos_safe_int(ev["revision"]):
        return False
    if ev["node"] not in VALID_NODES:
        return False
    if not is_pos_safe_int(ev["attempt"]):
        return False
    if ev["status"] not in VALID_STATUSES:
        return False
    if not is_nonempty_str(ev["key"]):
        return False
    ad = ev["artifactDigest"]
    if not (ad is None or is_nonempty_str(ad)):
        return False
    rid = ev["receiptId"]
    if not (rid is None or is_nonempty_str(rid)):
        return False
    return True


def compute_all_keys(inputs, cache):
    keys = {}
    digest_dicts = {}
    resolved_artifact = {}
    for node in NODES:
        deps = DEP_SPEC[node]
        values = []
        ddict = {}
        missing = False
        for field, ftype in deps:
            if ftype == "input":
                val = inputs.get(field)
            else:
                parent = PARENT[node]
                val = resolved_artifact.get(parent)
                if val is None:
                    missing = True
            ddict[field] = val
            values.append(val)
        key = None if missing else content_hash(values)
        ddict["cacheKey"] = key
        keys[node] = key
        digest_dicts[node] = ddict
        if key is not None and (node, key) in cache:
            resolved_artifact[node] = cache[(node, key)]["artifactDigest"]
        else:
            resolved_artifact[node] = None
    return keys, digest_dicts


def process_event(ev, working, request_revision):
    keys, _ = compute_all_keys(working["inputs"], working["cache"])
    node = ev["node"]

    if ev["revision"] != request_revision:
        return ("ignore", None)

    expected_key = keys[node]
    if expected_key is None:
        return ("ignore", None)
    if ev["key"] != expected_key:
        return ("ignore", None)

    status = ev["status"]
    if status == "succeeded":
        if not is_nonempty_str(ev["artifactDigest"]):
            return ("ignore", None)
    else:
        if ev["artifactDigest"] is not None:
            return ("ignore", None)

    if node in ("register", "publish") and status == "succeeded":
        expected_receipt = f"receipt:{node}:{ev['key']}"
        if ev["receiptId"] != expected_receipt:
            return ("ignore", None)
    else:
        if ev["receiptId"] is not None:
            return ("ignore", None)

    if (node, expected_key) in working["cache"]:
        if status == "succeeded":
            bound = working["cache"][(node, expected_key)]
            if ev["artifactDigest"] == bound["artifactDigest"]:
                return ("conflict", "STATUS_CONFLICT")
            return ("conflict", "EVIDENCE_CONFLICT")
        return ("conflict", "STATUS_CONFLICT")

    st = working["attempt"].get(node, {"status": "none", "attempt": 0})
    cur_status = st["status"]
    cur_attempt = st.get("attempt", 0)

    if cur_status == "none":
        if status == "started" and ev["attempt"] == 1:
            return ("accept", {"newStatus": "started", "attempt": 1})
        return ("ignore", None)

    if cur_status == "started":
        n = cur_attempt
        if ev["attempt"] < n:
            return ("ignore", None)
        if status in ("succeeded", "retryable_failed", "terminal_failed") and ev["attempt"] == n:
            return ("accept", {"newStatus": status, "attempt": n})
        return ("conflict", "STATUS_CONFLICT")

    if cur_status == "retryable_failed":
        n = cur_attempt
        if ev["attempt"] <= n:
            return ("ignore", None)
        if status == "started" and ev["attempt"] == n + 1:
            return ("accept", {"newStatus": "started", "attempt": n + 1})
        return ("conflict", "STATUS_CONFLICT")

    if cur_status == "terminal_failed":
        return ("conflict", "STATUS_CONFLICT")

    return ("conflict", "STATUS_CONFLICT")


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/pipeline")
async def pipeline(request: Request):
    try:
        raw = await request.json()
    except Exception:
        return err("INVALID_REQUEST")

    if not isinstance(raw, dict):
        return err("INVALID_REQUEST")

    session_id = raw.get("session")
    if not is_nonempty_str(session_id):
        return err("INVALID_REQUEST")

    revision = raw.get("revision")
    if not is_pos_safe_int(revision):
        return err("INVALID_REQUEST")

    inputs = raw.get("inputs")
    if not isinstance(inputs, dict):
        return err("INVALID_REQUEST")
    for f in REQUIRED_INPUT_FIELDS:
        if not is_nonempty_str(inputs.get(f)):
            return err("INVALID_REQUEST")

    events = raw.get("events")
    if not isinstance(events, list):
        return err("INVALID_REQUEST")

    for ev in events:
        if not validate_event_structure(ev):
            return err("INVALID_EVENT")

    try:
        with lock:
            session = sessions.get(session_id)

            if session is None:
                working = {
                    "revision": revision,
                    "inputs": dict(inputs),
                    "attempt": {},
                    "cache": {},
                    "accepted_ids": {},
                }
            elif revision == session["revision"]:
                if inputs != session["inputs"]:
                    return err("REVISION_CONFLICT")
                working = {
                    "revision": revision,
                    "inputs": dict(session["inputs"]),
                    "attempt": dict(session["attempt"]),
                    "cache": dict(session["cache"]),
                    "accepted_ids": dict(session["accepted_ids"]),
                }
            elif revision > session["revision"]:
                working = {
                    "revision": revision,
                    "inputs": dict(inputs),
                    "attempt": {},
                    "cache": dict(session["cache"]),
                    "accepted_ids": dict(session["accepted_ids"]),
                }
            else:
                return err("INVALID_REQUEST")

            accepted_out = []
            ignored_out = []
            conflict_code = None

            for ev in events:
                eid = ev["eventId"]
                canon = canonical_json(ev)

                if eid in working["accepted_ids"]:
                    if working["accepted_ids"][eid] == canon:
                        ignored_out.append(eid)
                        continue
                    conflict_code = "EVENT_ID_CONFLICT"
                    break

                result, info = process_event(ev, working, revision)

                if result == "ignore":
                    ignored_out.append(eid)
                elif result == "accept":
                    node = ev["node"]
                    new_status = info["newStatus"]
                    attempt = info["attempt"]
                    if new_status == "succeeded":
                        key = ev["key"]
                        working["cache"][(node, key)] = {
                            "artifactDigest": ev["artifactDigest"],
                            "eventId": eid,
                            "receiptId": ev["receiptId"],
                        }
                        working["attempt"][node] = {"status": "succeeded", "attempt": attempt, "eventId": eid}
                    else:
                        working["attempt"][node] = {"status": new_status, "attempt": attempt, "eventId": eid}
                    working["accepted_ids"][eid] = canon
                    accepted_out.append(eid)
                else:
                    conflict_code = info
                    break

            if conflict_code:
                return err(conflict_code)

            sessions[session_id] = working

            keys, digest_dicts = compute_all_keys(working["inputs"], working["cache"])
            nodes_out = []
            block_mode = None

            for node in NODES:
                if block_mode is not None:
                    action = "block"
                    reason = "UPSTREAM_TERMINAL" if block_mode == "TERMINAL" else "UPSTREAM_PENDING"
                    triggering = []
                else:
                    key = keys[node]
                    cached = key is not None and (node, key) in working["cache"]
                    if cached:
                        action = "reuse"
                        reason = "CACHE_HIT"
                        triggering = [working["cache"][(node, key)]["eventId"]]
                    else:
                        st = working["attempt"].get(node, {"status": "none"})
                        stat = st.get("status", "none")
                        if stat == "started":
                            action = "block"
                            reason = "RUNNING"
                            triggering = [st["eventId"]]
                            block_mode = "PENDING"
                        elif stat == "retryable_failed":
                            action = "rerun"
                            reason = "RETRYABLE_FAILURE"
                            triggering = [st["eventId"]]
                            block_mode = "PENDING"
                        elif stat == "terminal_failed":
                            action = "block"
                            reason = "TERMINAL_FAILURE"
                            triggering = [st["eventId"]]
                            block_mode = "TERMINAL"
                        else:
                            action = "rerun"
                            reason = "CACHE_MISS"
                            triggering = []
                            block_mode = "PENDING"

                nodes_out.append({
                    "node": node,
                    "action": action,
                    "reasonCodes": [reason],
                    "dependencyDigests": digest_dicts[node],
                    "triggeringEventIds": triggering,
                })

            return {
                "revision": revision,
                "acceptedEventIds": accepted_out,
                "ignoredEventIds": ignored_out,
                "nodes": nodes_out,
            }
    except Exception:
        return err("INVALID_REQUEST")