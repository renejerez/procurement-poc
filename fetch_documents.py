"""Scheduled download of procedure documents (step 03), in small, slow batches.

Two queues, used by two workflows on GitHub Actions:
  official   (.github/workflows/pipeline.yml)   the new contracts of the weekly update, split over the days until the next one;
  backfill   (.github/workflows/documents.yml)  past contracts, 100 every 3 hours: all of Covilhã, then a sample of Lisboa
                                                and Porto, then a sample of each district.

Each run:
  1. builds its queue from the databases of the release "dados" (only read, never written);
  2. downloads documents until its number of contracts or MAX_ERRORS errors, whichever comes first, with a pause between requests.
     The platforms are read at the same time, each one at its own slow pace, so a run takes fewer minutes;
  3. stops using a platform for the rest of the run when it says it is limiting us (HTTP 403 or 429)
     or doesn't answer MAX_REFUSALS times in a row;
  4. writes run_<date>_<queue>.jsonl (one line per contract) and run_<date>_<queue>_<n>.zip (the files) to the inbox folder.

The workflow stores those files in the GitHub release "documentos-<year>-<month>", and 03_documents.ipynb then
extracts the text and writes it to the database.

    python fetch_documents.py --queue backfill --limit 5     a small test
    python fetch_documents.py --queue official --dry-run     show the queue, download nothing
"""
import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import threading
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

# ── Official queue: the new contracts of the weekly update ───────────────────────────────
WEEKLY_MUNICIPALITIES = ["Covilhã"]
WEEKLY_MAX_PER_DAY = 40     # even if the update brings many contracts at once; the rest waits for the next days
UPDATE_WEEKDAY = 6          # IMPIC publishes on Sundays (Monday = 0): the week's contracts are split over the days until then

# ── Backfill queue: past contracts, in this order ────────────────────────────────────────
BACKFILL_PER_RUN = 100
# Each stage starts when the one before has nothing left. None = every contract; a number = a random sample of that
# many contracts (some of them turn out to have no documents).
MUNICIPALITIES = [("Covilhã", None), ("Lisboa", 200), ("Porto", 200)]
PER_DISTRICT = 200          # then a sample of each district, from the one with most contracts to the one with fewest
                            # (without the municipalities above, which have their own stage). 0 = no district stage
NOT_DISTRICTS = {"Portugal Continental", "Consulado situados no estrangeiro"}   # appear as districts in the data
RETRIES_PER_RUN = 10        # contracts that failed before get up to this many places, at the end of the run

# ── Limits of one run ────────────────────────────────────────────────────────────────────
MAX_ERRORS = 10             # a run ends after this many contracts with an error
MAX_TRIES = 3               # a contract whose own page fails this many times is given up (for example, Vortal answers "500")...
MAX_TRIES_REFUSED = 8       # ...and one that failed this many times for any reason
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
OWN_ERROR = re.compile(r"error: \w+: ")     # a problem of that contract; "error: HTTP 429" or "error: Timeout" are the platform's


def read_inbox():
    """Contracts tried by earlier runs: {contract: status}, {contract: time of the last try} and the contracts given up."""
    status, last_try, own, tries = {}, {}, {}, {}
    for path in sorted(INBOX.glob("run_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cid = rec["contract_id"]
            status[cid], last_try[cid] = rec["status"], rec["fetched_at"]
            if rec["status"].startswith("error"):
                tries[cid] = tries.get(cid, 0) + 1
                own[cid] = own.get(cid, 0) + bool(OWN_ERROR.match(rec["status"]))
    given_up = {cid for cid in tries if own[cid] >= MAX_TRIES or tries[cid] >= MAX_TRIES_REFUSED}
    return status, last_try, given_up


def plan_backfill(contracts, status, last_try, given_up, limit):
    """The stages, turned into a queue. contracts = (contract, link, municipality stage or None, district), newest first;
    status = {contract: status} of everything tried before. Returns the (contract, link) list and a summary per stage."""
    groups = {name: [] for name, _ in MUNICIPALITIES}
    districts = {}
    for cid, link, stage, district in contracts:
        if stage:
            groups[MUNICIPALITIES[stage - 1][0]].append((cid, link))
        elif district and PER_DISTRICT and district not in NOT_DISTRICTS:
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
            new = new[:max(0, target - (len(rows) - len(new)))]   # the ones already tried count
        failed = [r for r in rows if status.get(r[0], "").startswith("error") and r[0] not in given_up]
        fresh += new
        retries += failed
        summary.append((name, with_documents, target, len(new), len(failed)))
    retries.sort(key=lambda r: last_try[r[0]])                   # the one tried longest ago goes first
    places = min(RETRIES_PER_RUN, limit // 10)                   # at the end, so failures never hold up the next stage
    n = limit - min(places, len(retries))
    return fresh[:n] + retries[:places] + fresh[n:] + retries[places:], summary


def plan_official(contracts, status, last_try, given_up, today):
    """The week's new contracts still to fetch, oldest first, and today's share. contracts = (contract, link)."""
    left = [r for r in contracts if r[0] not in given_up and (r[0] not in status or status[r[0]].startswith("error"))]
    left.sort(key=lambda r: last_try.get(r[0], ""))              # never tried first; the sort keeps the order inside each group
    supported = sum(platform_of(link) in FETCHERS for _, link in left)
    days = (UPDATE_WEEKDAY - today.weekday()) % 7 or 7           # days until the next update, counting today
    return left, min(WEEKLY_MAX_PER_DAY, math.ceil(supported / days)), days


def show_plan(summary, show=print):
    for name, with_documents, target, new, failed in summary:
        if new or failed:
            goal = f" (sample of {target})" if target else ""
            show(f"  {name}{goal}: {with_documents} with documents, {new} to fetch, {failed} failed before")


def load_queue(which, limit):
    """(contracts to fetch, how many this run may try)"""
    status, last_try, given_up = read_inbox()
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
        # contracts that arrived with a weekly update belong to the official queue; the table is created by 02
        has_dates = con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE table_name = 'contract_first_seen'").fetchone()[0]
        weekly = con.execute("""
            SELECT c.contract_id, c.documents_link
            FROM contracts c JOIN contract_first_seen s USING (contract_id)
            WHERE s.link_first_seen > TIMESTAMP '1970-01-01' AND c.documents_link LIKE 'http%'
              AND c.contract_id IN (SELECT contract_id FROM contract_locations WHERE list_contains(?::VARCHAR[], municipality))
            ORDER BY s.link_first_seen, c.contract_id
        """, [WEEKLY_MUNICIPALITIES]).fetchall() if has_dates else []
        contracts = con.execute("""
        SELECT c.contract_id, c.documents_link, l.stage, l.district
        FROM contracts c
        JOIN (SELECT contract_id, MIN(NULLIF(list_position(?::VARCHAR[], municipality), 0)) AS stage,
                     MIN(district) FILTER (WHERE country = 'Portugal' AND district NOT ILIKE '%determinad%') AS district
              FROM contract_locations GROUP BY contract_id) l USING (contract_id)
        WHERE c.documents_link IS NOT NULL
        ORDER BY c.publication_date DESC, c.contract_id DESC
        """, [[name for name, _ in MUNICIPALITIES]]).fetchall() if which == "backfill" else []
    finally:
        con.close()

    if which == "official":
        if not has_dates:
            log("contract_first_seen does not exist yet: notebook 02 creates it in the first weekly update")
        queue, share, days = plan_official(weekly, status, last_try, given_up, datetime.now(timezone.utc).date())
        log(f"official: {len(weekly)} contracts came with the weekly updates, {len(queue)} still to fetch in {days} days, "
            f"so {share} today; {sum(r[0] in given_up for r in weekly)} given up")
        return queue, share if limit is None else limit
    limit = BACKFILL_PER_RUN if limit is None else limit
    weekly_ids = {r[0] for r in weekly}
    queue, summary = plan_backfill([r for r in contracts if r[0] not in weekly_ids], status, last_try, given_up, limit)
    log(f"backfill: {len(queue)} contracts to fetch, up to {limit} now; {len(given_up)} given up")
    show_plan(summary, log)
    (DB.parent / "backfill_left.txt").write_text(str(sum(s[3] for s in summary) - limit))   # pipeline.py: is there more to do?
    return queue, limit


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
def run(which, limit=None, dry_run=False):
    queue, limit = load_queue(which, limit)
    if dry_run:
        for cid, link in queue[:limit]:
            print(cid, platform_of(link))
        return

    stem = f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{which}"
    archive = Archive(stem)

    def record(cid, platform, status, files=()):
        with open(INBOX / f"{stem}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"contract_id": cid, "platform": platform, "status": status,
                                "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                                "files": list(files)}, ensure_ascii=False) + "\n")

    start, count, refused = time.time(), {"tried": 0, "errors": 0}, []
    lock, reasons = threading.Lock(), []

    def work(platform, contracts):
        """One platform, one request at a time. The limits on contracts and errors are shared by all the platforms."""
        refusals = 0
        for k, (cid, link) in enumerate(contracts):
            if k:
                time.sleep(random.uniform(*PAUSE_CONTRACT))
            with lock:
                stop = (f"{limit} contracts" if count["tried"] >= limit else
                        f"{count['errors']} errors" if count["errors"] >= MAX_ERRORS else
                        f"{MAX_MINUTES} minutes" if time.time() - start > MAX_MINUTES * 60 else None)
                if stop:
                    return reasons.append(stop)
                count["tried"] += 1
                n = count["tried"]
            try:
                files = FETCHERS[platform](link)
                with lock:
                    saved = archive.save(cid, files) if files else []
                    status = "ok" if saved else "no_documents"
                    record(cid, platform, status, saved)
                    log(f"[{n}] {cid} {platform}: {status}, {len(saved)} files")
                refusals = 0
            except Refused as e:
                with lock:
                    count["errors"] += 1
                    record(cid, platform, f"error: {e}")
                    log(f"[{n}] {cid} {platform}: {e} (error {count['errors']})")
                refusals += 1
                if e.explicit or refusals >= MAX_REFUSALS:
                    log(f"{platform} is refusing or not answering: left alone until the next run")
                    return refused.append(platform)
                time.sleep(PAUSE_AFTER_REFUSAL)
            except Exception as e:                                # a problem with this contract only
                with lock:
                    count["errors"] += 1
                    record(cid, platform, f"error: {type(e).__name__}: {e}"[:300])
                    log(f"[{n}] {cid} {platform}: {type(e).__name__}: {e} (error {count['errors']})"[:300])
                refusals = 0

    by_platform = {}
    for cid, link in queue:
        platform = platform_of(link)
        if platform in FETCHERS:
            by_platform.setdefault(platform, []).append((cid, link))
        else:                                                     # no request made, so it doesn't use up the limit
            record(cid, platform, "unsupported_platform")
    threads = [threading.Thread(target=work, args=item) for item in by_platform.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    reason = reasons[0] if reasons else f"no answer from {', '.join(refused)}" if refused else "nothing left to fetch"
    log(f"finished ({reason}): {count['tried']} contracts tried, {count['errors']} errors, {(time.time() - start) / 60:.0f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", choices=["official", "backfill"], required=True)
    parser.add_argument("--limit", type=int, default=None, help="contracts in this run (default: the daily share)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    INBOX.mkdir(parents=True, exist_ok=True)
    run(args.queue, args.limit, args.dry_run)
