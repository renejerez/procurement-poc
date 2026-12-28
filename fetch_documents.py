"""Scheduled download of procedure documents (step 03), in small, slow batches.

GitHub Actions runs it every 6 hours (.github/workflows/documents.yml). Each run:
  1. builds the queue from procurement.duckdb, the copy published by notebook 04 (only read, never written):
     all of Covilhã, then a sample of Lisboa and Porto, then a sample of each district;
  2. downloads documents until MAX_CONTRACTS contracts or MAX_ERRORS errors, whichever comes first,
     with a pause between requests;
  3. stops using a platform for the rest of the run when it says it is limiting us (HTTP 403 or 429)
     or doesn't answer MAX_REFUSALS times in a row;
  4. writes run_<date>.jsonl (one line per contract) and run_<date>_<n>.zip (the files) to the inbox folder.

The workflow stores those files in the GitHub release "documentos-<year>-<month>". 03_documents.ipynb then
loads them in Colab, extracts the text and writes it to the database.

    python fetch_documents.py --limit 5       a small test
    python fetch_documents.py --dry-run       show the queue, download nothing
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import requests

DATA = Path("data")
DB = DATA / "procurement.duckdb"
RAG_DB = DATA / "rag.duckdb"          # documents and their log, once they are in their own file
INBOX = DATA / "docs_inbox"

# ── What to fetch, in this order ─────────────────────────────────────────────────────────
# Each stage starts when the one before has nothing left. None = every contract; a number = a random sample
# that stops at that many contracts WITH documents (contracts without documents are replaced by others).
MUNICIPALITIES = [("Covilhã", None), ("Lisboa", 200), ("Porto", 200)]
PER_DISTRICT = 200          # then a sample of each district, from the one with most contracts to the one with fewest
                            # (without the municipalities above, which have their own stage). 0 = no district stage
RETRIES_PER_RUN = 10        # contracts that failed before get up to this many places, at the end of the run

# ── Limits of one run ────────────────────────────────────────────────────────────────────
MAX_CONTRACTS = 100         # a run ends after this many contracts...
MAX_ERRORS = 10             # ...or after this many contracts with an error
MAX_REFUSALS = 3            # refusals in a row before a platform is left alone until the next run
MAX_MINUTES = 50            # safety stop, below the time limit of the workflow
PAUSE_CONTRACT = (5, 10)    # seconds between two contracts (random, within this range)
PAUSE_REQUEST = 2           # seconds between two requests of the same contract
PAUSE_AFTER_REFUSAL = 30    # extra seconds to wait after a refusal
MAX_ZIP_MB = 1000           # start a new zip above this size (a GitHub release file must be under 2 GiB)

VORTAL_API = "https://community.vortal.biz/public/api"
http = requests.Session()
http.headers["User-Agent"] = "procurement-poc (UBI MSc research)"


class Refused(Exception):
    """The platform is limiting us or not answering. explicit=True: it said so (HTTP 403 or 429)."""
    def __init__(self, message, explicit=False):
        super().__init__(message)
        self.explicit = explicit


def log(message):
    print(f"{datetime.now(timezone.utc):%H:%M:%S}  {message}", flush=True)


# ── Fetchers: same platforms and same calls as 03_documents.ipynb ────────────────────────
def get(url, timeout=(20, 120), **kwargs):
    try:
        r = http.get(url, timeout=timeout, **kwargs)
    except (requests.ConnectionError, requests.Timeout) as e:
        raise Refused(type(e).__name__) from e
    if r.status_code in (403, 429):
        raise Refused(f"HTTP {r.status_code}", explicit=True)
    if r.status_code in (502, 503, 504):
        raise Refused(f"HTTP {r.status_code}")
    r.raise_for_status()
    return r


def get_json(url, **kwargs):
    try:
        return get(url, timeout=(20, 30), **kwargs).json()
    except ValueError as e:      # an empty or HTML page where the API normally sends JSON
        raise Refused("answer is not JSON") from e


def fetch_vortal(link):
    uid = link.rstrip("/").split("/")[-1]
    info = get_json(f"{VORTAL_API}/PublicTenderDocuments/GetPublicTenderInformation",
                    params={"uniqueIdentifierEncrypted": uid}) or {}
    notice = re.search(r"PT1\.NTC\.\d+", info.get("contractNoticeUrl") or "")
    if not notice:
        return []
    time.sleep(PAUSE_REQUEST)
    docs = get_json(f"{VORTAL_API}/ContractNoticeDetail/GetContractNoticeDocuments",
                    params={"contractNoticeUId": notice.group(0)}) or []
    files = []
    for d in docs:
        time.sleep(PAUSE_REQUEST)
        files.append((d["name"], d["downloadUrl"], get(d["downloadUrl"]).content))
    return files


def fetch_acingov(link):
    content = get(link).content
    if not content.startswith(b"PK"):        # not a ZIP, e.g. an error page
        return []
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        return [(name, f"{link}#{name}", z.read(name)) for name in z.namelist() if not name.endswith("/")]


FETCHERS = {"community.vortal.biz": fetch_vortal, "www.acingov.pt": fetch_acingov}


def platform_of(link):
    m = re.match(r"https?://([^/]+)", link)
    return m.group(1) if m else "unknown"


# ── Queue ────────────────────────────────────────────────────────────────────────────────
def read_inbox():
    """Contracts tried by earlier runs: {contract: status} and {contract: time of the last try}."""
    status, last_try = {}, {}
    for path in sorted(INBOX.glob("run_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            status[rec["contract_id"]], last_try[rec["contract_id"]] = rec["status"], rec["fetched_at"]
    return status, last_try


def plan_queue(contracts, status, last_try, limit):
    """The stages, turned into a queue. contracts = (contract, link, municipality stage or None, district), newest first;
    status = {contract: status} of everything tried before. Returns the (contract, link) list and a summary per stage."""
    groups = {name: [] for name, _ in MUNICIPALITIES}
    districts = {}
    for cid, link, stage, district in contracts:
        if stage:
            groups[MUNICIPALITIES[stage - 1][0]].append((cid, link))
        elif district and PER_DISTRICT:
            districts.setdefault(district, []).append((cid, link))
    stages = [(name, target, groups[name]) for name, target in MUNICIPALITIES]
    stages += [(f"distrito {d}", PER_DISTRICT, rows) for d, rows in sorted(districts.items(), key=lambda kv: -len(kv[1]))]

    fresh, retries, summary = [], [], []
    for name, target, rows in stages:
        with_documents = sum(status.get(cid) == "ok" for cid, _ in rows)
        if target:
            rows = [r for r in rows if platform_of(r[1]) in FETCHERS]
        new = [r for r in rows if r[0] not in status]
        if target:                                               # always the same random order, so runs continue the sample
            new.sort(key=lambda r: hashlib.md5(str(r[0]).encode()).hexdigest())
            new = new[:max(0, target - with_documents)]
        failed = [r for r in rows if status.get(r[0], "").startswith("error")]
        fresh += new
        retries += failed
        summary.append((name, with_documents, target, len(new), len(failed)))
    retries.sort(key=lambda r: last_try[r[0]])                   # the one tried longest ago goes first
    places = min(RETRIES_PER_RUN, limit // 10)                   # at the end, so failures never hold up the next stage
    n = limit - min(places, len(retries))
    return fresh[:n] + retries[:places] + fresh[n:] + retries[places:], summary


def show_plan(summary, show=print):
    for name, with_documents, target, new, failed in summary:
        if new or failed:
            goal = f" of {target}" if target else ""
            show(f"  {name}: {with_documents}{goal} with documents, {new} to fetch, {failed} failed before")


def load_queue(limit):
    status, last_try = read_inbox()
    con = duckdb.connect(str(DB), read_only=True)
    try:
        log_table = "document_fetch_log"
        if RAG_DB.exists():
            con.execute(f"ATTACH '{RAG_DB.as_posix()}' AS rag (READ_ONLY)")
            log_table = "rag.document_fetch_log"
        # without the log every contract already fetched would be downloaded again, so a missing table stops the run
        for cid, st, at in con.execute("SELECT contract_id, status, strftime(fetched_at, '%Y-%m-%d %H:%M:%S') "
                                       f"FROM {log_table}").fetchall():
            if cid not in status or status[cid].startswith("error") and not st.startswith("error"):
                status[cid], last_try[cid] = st, at
        contracts = con.execute("""
        SELECT c.contract_id, c.documents_link, l.stage, l.district
        FROM contracts c
        JOIN (SELECT contract_id, MIN(NULLIF(list_position(?::VARCHAR[], municipality), 0)) AS stage,
                     MIN(district) FILTER (WHERE country = 'Portugal' AND district NOT ILIKE '%determinad%') AS district
              FROM contract_locations GROUP BY contract_id) l USING (contract_id)
        WHERE c.documents_link IS NOT NULL
        ORDER BY c.publication_date DESC, c.contract_id DESC
        """, [[name for name, _ in MUNICIPALITIES]]).fetchall()
    finally:
        con.close()
    return plan_queue(contracts, status, last_try, limit)


# ── Saving ───────────────────────────────────────────────────────────────────────────────
def safe_path(contract_id, file_name):
    """Path relative to data/, without characters or lengths that Windows rejects."""
    parts = []
    for p in re.split(r"[/\\]", file_name):
        p = re.sub(r'[<>:"|?*\x00-\x1f]', "_", p).strip(" .")
        if p:
            stem, ext = os.path.splitext(p)
            parts.append(stem[:100].rstrip() + ext[:10])
    return Path("docs", str(contract_id), *(parts or ["documento"]))


class Archive:
    """The zip files of one run. A contract's files always go together into the same zip."""
    def __init__(self, stem):
        self.stem, self.n = stem, 1

    def save(self, contract_id, files):
        path = INBOX / f"{self.stem}_{self.n}.zip"
        if path.exists() and path.stat().st_size > MAX_ZIP_MB * 1e6:
            self.n += 1
            path = INBOX / f"{self.stem}_{self.n}.zip"
        saved, used = [], set()
        with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as z:
            for name, url, content in files:
                rel = safe_path(contract_id, name)
                base, n = rel, 1
                while rel.as_posix().lower() in used:             # two files with the same name
                    n += 1
                    rel = base.with_name(f"{base.stem}_{n}{base.suffix}")
                used.add(rel.as_posix().lower())
                z.writestr(rel.as_posix(), content)
                saved.append({"file_name": name, "url": url, "local_path": rel.as_posix(),
                              "size_bytes": len(content), "archive": path.name})
        return saved


# ── One run ──────────────────────────────────────────────────────────────────────────────
def run(limit, dry_run=False):
    queue, summary = load_queue(limit)
    log(f"{len(queue)} contracts to fetch; this run stops at {limit} contracts or {MAX_ERRORS} errors")
    show_plan(summary, log)
    if dry_run:
        for cid, link in queue[:limit]:
            print(cid, platform_of(link))
        return

    stem = f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    archive = Archive(stem)

    def record(cid, platform, status, files=()):
        with open(INBOX / f"{stem}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"contract_id": cid, "platform": platform, "status": status,
                                "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                                "files": list(files)}, ensure_ascii=False) + "\n")

    start, tried, errors = time.time(), 0, 0
    refusals, stopped = {}, set()                                 # per platform
    reason = "nothing left to fetch"
    for cid, link in queue:
        platform = platform_of(link)
        if platform in stopped:
            continue
        if platform not in FETCHERS:                              # no request made, so it doesn't use up the limit
            record(cid, platform, "unsupported_platform")
            continue
        if tried >= limit:
            reason = f"{limit} contracts"
            break
        if errors >= MAX_ERRORS:
            reason = f"{errors} errors"
            break
        if time.time() - start > MAX_MINUTES * 60:
            reason = f"{MAX_MINUTES} minutes"
            break
        if tried:
            time.sleep(random.uniform(*PAUSE_CONTRACT))
        tried += 1
        try:
            files = FETCHERS[platform](link)
            saved = archive.save(cid, files) if files else []
            status = "ok" if saved else "no_documents"
            record(cid, platform, status, saved)
            refusals[platform] = 0
            log(f"[{tried}] {cid} {platform}: {status}, {len(saved)} files")
        except Refused as e:
            errors += 1
            record(cid, platform, f"error: {e}")
            log(f"[{tried}] {cid} {platform}: {e} (error {errors})")
            refusals[platform] = refusals.get(platform, 0) + 1
            if e.explicit or refusals[platform] >= MAX_REFUSALS:
                stopped.add(platform)
                log(f"{platform} is refusing or not answering: left alone until the next run")
            elif errors < MAX_ERRORS:
                time.sleep(PAUSE_AFTER_REFUSAL)
        except Exception as e:                                    # a problem with this contract only
            errors += 1
            refusals[platform] = 0
            record(cid, platform, f"error: {type(e).__name__}: {e}"[:300])
            log(f"[{tried}] {cid} {platform}: {type(e).__name__}: {e} (error {errors})"[:300])
    if stopped and reason.startswith("nothing"):
        reason = f"no answer from {', '.join(sorted(stopped))}"
    log(f"finished ({reason}): {tried} contracts tried, {errors} errors, {(time.time() - start) / 60:.0f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=MAX_CONTRACTS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    INBOX.mkdir(parents=True, exist_ok=True)
    run(args.limit, args.dry_run)
