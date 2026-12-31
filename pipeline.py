"""Helper of the workflows in .github/workflows (pipeline.yml and documents.yml).

Only one of the two workflows runs at a time. The release "dados" holds the main copy of the databases and pipeline_state.json, the record of the last finished run.

    python pipeline.py check official        is there work today? are there new IMPIC files? (writes the step outputs)
    python pipeline.py check backfill        did 3 hours pass, and are there minutes left?
    python pipeline.py download              databases and the record of earlier document runs -> data/
    python pipeline.py run 01_collection.ipynb 02_storage.ipynb     executes notebooks, printing what they print
    python pipeline.py store                 the documents just downloaded -> release documentos-<year>-<month>
    python pipeline.py publish [--collected] databases -> release "dados", after checking them
"""
import argparse
import calendar
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

DATA = Path("data")
INBOX = DATA / "docs_inbox"
NEW_STAMPS = Path("new_stamps.json")
VERSIONS = DATA / "versions.json"         # which files of "dados" this run started from
API = f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{os.environ.get('GITHUB_REPOSITORY', '')}"
HEADERS = {"Authorization": f"Bearer {os.environ.get('GITHUB_TOKEN', '')}", "X-GitHub-Api-Version": "2022-11-28"}

# ── GitHub Actions minutes ───────────────────────────────────────────────────────────────
# GitHub Free gives a private repository 2,000 minutes a month. The backfill stops before using the ones the official workflow needs.
MINUTES_PER_MONTH = int(os.environ.get("MINUTES_PER_MONTH") or 2000)
OFFICIAL_PER_DAY = 17             # minutes kept for the official workflow, for each day left in the month
BACKFILL_RUN = 45                 # minutes one backfill run may need
BACKFILL_EVERY_HOURS = 2.5        # a little under 3, because GitHub starts scheduled runs late

DADOS, BACKUP, STATE = "dados", "copia-seguranca", "pipeline_state.json"
MAIN_DB, RAG_DB = "procurement.duckdb", "rag.duckdb"
MAX_ASSET = 2 * 1024**3           # GitHub only accepts release files under 2 GiB
WARN_ASSET = 1.7 * 1024**3
DATASETS = os.environ.get("DATASETS_URL", "https://dados.gov.pt/api/1/datasets/")
DATASET = "contratos-publicos-portal-base-impic-contratos-de-2012-a-2026"
COUNTS = {MAIN_DB: ["contracts", "entities", "contract_parties"], RAG_DB: ["documents", "document_fetch_log", "rag_chunks"]}


# ── GitHub releases ──────────────────────────────────────────────────────────────────────
def gh(method, url, ok=(200, 201, 204), tries=4, **kwargs):
    for n in range(1, tries + 1):
        try:
            r = requests.request(method, url, headers={**HEADERS, **kwargs.pop("headers", {})}, timeout=(20, 1800), **kwargs)
            if r.status_code < 500 or n == tries:
                break
        except (requests.ConnectionError, requests.Timeout):
            if n == tries or "data" in kwargs:       # a file half sent can't be sent again from here: upload() retries it
                raise
        time.sleep(5 * n)
    if r.status_code not in ok:
        raise RuntimeError(f"GitHub {method} {url.split('/repos/')[-1]}: HTTP {r.status_code} {r.text[:300]}")
    return r


def pages(url):
    page = 1
    while True:
        items = gh("GET", url, params={"per_page": 100, "page": page}).json()
        yield from items
        if len(items) < 100:
            return
        page += 1


class Changed(RuntimeError):
    pass


def release(tag, title=None, notes=""):
    """The release with this tag. With a title, creates it if it doesn't exist."""
    r = gh("GET", f"{API}/releases/tags/{tag}", ok=(200, 404))
    if r.status_code == 404:
        if title is None:
            return None
        r = gh("POST", f"{API}/releases", json={"tag_name": tag, "name": title, "body": notes, "make_latest": "false"})
    return r.json()


def assets_of(rel):
    return {a["name"]: a for a in pages(f"{API}/releases/{rel['id']}/assets")} if rel else {}


def fetch_asset(asset, path):
    part = Path(f"{path}.part")
    with gh("GET", asset["url"], headers={"Accept": "application/octet-stream"}, stream=True) as r, open(part, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    if part.stat().st_size != asset["size"]:
        raise RuntimeError(f"{asset['name']}: the download is incomplete")
    part.replace(path)


def upload(rel, path, name=None, replaces=None):
    """Sends a file under a temporary name and only then replaces the old one, so a failed upload never loses it.
    replaces = id of the file it was made from: if someone else changed it in the meantime, nothing is replaced."""
    name = name or Path(path).name
    url = rel["upload_url"].split("{")[0]
    for n in range(1, 4):
        existing = assets_of(rel)
        if f"{name}.new" in existing:
            gh("DELETE", existing[f"{name}.new"]["url"])
        try:
            with open(path, "rb") as f:
                new = gh("POST", url, params={"name": f"{name}.new"}, data=f, tries=1,
                         headers={"Content-Type": "application/octet-stream"}).json()
            break
        except (RuntimeError, requests.RequestException) as e:
            if n == 3:
                raise
            print(f"{name}: {type(e).__name__}, trying again")
            time.sleep(20 * n)
    if new["size"] != Path(path).stat().st_size:
        raise RuntimeError(f"{name}: the upload is incomplete; the old file was kept")
    existing = assets_of(rel)
    if replaces is not None and existing.get(name, {}).get("id") != replaces:
        gh("DELETE", new["url"])
        raise Changed(f"{name} was changed on GitHub while this was running, so it was not replaced")
    if name in existing:
        gh("DELETE", existing[name]["url"])
    gh("PATCH", new["url"], json={"name": name})
    print(f"{rel['tag_name']}/{name}: {new['size'] / 1e6:.1f} MB")
    return new["id"]


def dados_assets():
    """The files of "dados". If a run stopped between deleting an old file and renaming the new one, finishes the job."""
    rel = release(DADOS)
    if rel is None:
        sys.exit('The release "dados" does not exist: publish the databases once with notebook 04 (PUBLICAR_BASE_DE_DADOS = True).')
    found = assets_of(rel)
    for name in (MAIN_DB, RAG_DB):
        if name not in found and f"{name}.new" in found:
            found[name] = gh("PATCH", found[f"{name}.new"]["url"], json={"name": name}).json()
    return rel, found


def read_state(found):
    if STATE not in found:
        return {}
    return gh("GET", found[STATE]["url"], headers={"Accept": "application/octet-stream"}).json()


# ── Commands ─────────────────────────────────────────────────────────────────────────────
def output(**values):
    for k, v in values.items():
        print(f"{k} = {v}")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write(f"{k}={v}\n")


def warn(message):
    print(f"::warning::{message}")


def impic_stamps():
    """{file: date of the last update} of the current and the previous year, or None if dados.gov.pt doesn't answer."""
    for n in range(1, 4):
        try:
            r = requests.get(f"{DATASETS}{DATASET}/", timeout=(20, 60))
            if r.status_code == 404:           # the address has the last year in it: search by title, as notebook 01 does
                r = requests.get(DATASETS, params={"q": "contratos públicos portal base impic", "page_size": 20}, timeout=(20, 60))
                r.raise_for_status()
                found = [d for d in r.json()["data"] if d["title"].startswith("Contratos Públicos - Portal Base")]
                meta = found[0] if len(found) == 1 else {"resources": []}
            else:
                r.raise_for_status()
                meta = r.json()
            wanted = {f"contratos{y}.zip" for y in (date.today().year - 1, date.today().year)}
            return {x["title"]: x["last_modified"][:19] for x in meta["resources"] if x["title"] in wanted} or None
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"dados.gov.pt: {type(e).__name__} (try {n} of 3)")
            time.sleep(15 * n)
    return None


def minutes_used():
    """Minutes used this month by all the workflows of this repository (each run rounded up, as GitHub does)."""
    total, page = 0, 1
    while True:
        r = gh("GET", f"{API}/actions/runs", params={"created": f">={date.today():%Y-%m}-01", "per_page": 100, "page": page})
        runs = r.json()["workflow_runs"]
        for run in runs:
            began, ended = (datetime.fromisoformat(run[k].replace("Z", "+00:00")) for k in ("run_started_at", "updated_at"))
            total += max(1, math.ceil((ended - began).total_seconds() / 60))
        if len(runs) < 100:
            return total
        page += 1


def check_backfill(state):
    if os.environ.get("GITHUB_EVENT_NAME") != "schedule":
        return output(run="true")
    now = datetime.now(timezone.utc)
    starts = [name[4:19] for rel in pages(f"{API}/releases") if rel["tag_name"].startswith("documentos-")
              for name in assets_of(rel) if name.startswith("run_") and name.endswith(".jsonl") and "official" not in name]
    if starts:
        hours = (now - datetime.strptime(max(starts), "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)) / timedelta(hours=1)
        wait = BACKFILL_EVERY_HOURS if state.get("backfill_left", 1) > 0 else 7 * 24    # at the end only old errors are left
        if hours < wait:
            print(f"the last run was {hours:.1f} hours ago: nothing to do yet")
            return output(run="false")
    days = calendar.monthrange(now.year, now.month)[1] - now.day + 1
    used, reserved = minutes_used(), days * OFFICIAL_PER_DAY
    print(f"minutes this month: {used} used, {reserved} kept for the official workflow, limit {MINUTES_PER_MONTH}")
    if used + reserved + BACKFILL_RUN > MINUTES_PER_MONTH:
        warn("The free minutes left this month are kept for the official workflow. The backfill continues by itself next month.")
        return output(run="false")
    output(run="true")


def check(args):
    _, found = dados_assets()
    for name in (MAIN_DB, RAG_DB):
        if name not in found:
            sys.exit(f"{name} is not in the release \"dados\": run notebook 10 once and publish both files with notebook 04.")
    state = read_state(found)
    if args.workflow == "backfill":
        return check_backfill(state)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if os.environ.get("GITHUB_EVENT_NAME") == "schedule" and state.get("last_run") == today:
        print("today's run already finished: nothing to do")
        return output(run="false", collect="false")
    stamps = impic_stamps()
    if stamps is None:
        warn("dados.gov.pt did not answer: today only documents. The weekly update is tried again tomorrow.")
    collect = stamps is not None and stamps != state.get("stamps")
    if os.environ.get("COLLECT") == "no":
        collect = False
    if collect:
        NEW_STAMPS.write_text(json.dumps(stamps))
    print(f"IMPIC files: {stamps} | last loaded: {state.get('stamps')}")
    output(run="true", collect=str(collect).lower())


def download(_):
    INBOX.mkdir(parents=True, exist_ok=True)
    _, found = dados_assets()
    for name in (MAIN_DB, RAG_DB):
        if name in found:
            fetch_asset(found[name], DATA / name)
            print(f"{name}: {found[name]['size'] / 1e6:.0f} MB")
    VERSIONS.write_text(json.dumps({name: found[name]["id"] for name in (MAIN_DB, RAG_DB) if name in found}))
    runs = 0
    for rel in pages(f"{API}/releases"):
        if rel["tag_name"].startswith("documentos-"):
            for name, asset in assets_of(rel).items():
                if name.startswith("run_") and name.endswith(".jsonl"):
                    fetch_asset(asset, INBOX / name)
                    runs += 1
    (DATA / "started").touch()
    print(f"{runs} earlier document runs")


def run_notebooks(args):
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    for name in args.notebooks:
        print(f"\n════ {name}", flush=True)
        nb, start = nbformat.read(name, as_version=4), time.time()

        def show(cell, cell_index, execute_reply=None):
            for o in cell.get("outputs", []):
                text = o.get("text") or o.get("data", {}).get("text/plain") or ""
                if text and not text.startswith("<") and "FloatProgress" not in text:
                    print(text[:6000].rstrip(), flush=True)

        try:
            NotebookClient(nb, timeout=None, kernel_name="python3", on_cell_executed=show).execute()
        except CellExecutionError as e:
            sys.exit(f"{name} failed:\n" + re.sub(r"\x1b\[[0-9;]*m", "", str(e))[-2500:])
        print(f"════ {name}: {(time.time() - start) / 60:.1f} min", flush=True)


def store(_):
    started = (DATA / "started").stat().st_mtime
    new = [p for p in sorted(INBOX.glob("run_*")) if p.stat().st_mtime > started and p.suffix in (".zip", ".jsonl")]
    if not any(p.suffix == ".jsonl" for p in new):
        return print("no new documents to store")
    tag = f"documentos-{datetime.now(timezone.utc):%Y-%m}"
    rel = release(tag, tag, "Procedure documents downloaded by the scheduled runs. Loaded by 03_documents.ipynb.")
    # the zips go first: a run's .jsonl must never point to files that are not there yet
    for p in sorted(new, key=lambda p: p.suffix != ".zip"):
        upload(rel, p)


def count_rows(path, tables):
    import duckdb
    with duckdb.connect(str(path), read_only=True) as con:
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}


def publish(args):
    rel, found = dados_assets()
    state = read_state(found)
    versions = json.loads(VERSIONS.read_text())
    for name in versions:
        if found[name]["id"] != versions[name]:
            sys.exit(f"{name} was changed on GitHub during this run, so nothing was replaced. The next run includes these documents.")
    files = ([MAIN_DB] if args.collected else []) + [RAG_DB]
    counts = state.get("counts", {})
    for name in files:                      # check everything before replacing anything
        path = DATA / name
        size, now, before = path.stat().st_size, count_rows(path, COUNTS[name]), counts.get(name, {})
        print(f"{name}: {size / 1e6:.0f} MB, {now}, before: {before or 'first run'}")
        if size >= MAX_ASSET:
            sys.exit(f"{name} is 2 GiB or more and GitHub does not accept it. Nothing was replaced.")
        if size > WARN_ASSET:
            warn(f"{name} has {size / 1e9:.2f} GB: it will soon reach GitHub's limit of 2 GiB")
        lost = {t: (before[t], now[t]) for t in now if now[t] < 0.98 * before.get(t, 0)}
        if lost:
            sys.exit(f"{name} lost rows, (before, now) = {lost}. Nothing was replaced.")
        counts[name] = now
    if args.collected:                      # once a week, the databases as they were before this run
        backup = release(BACKUP, "Cópia de segurança", "As bases de dados antes da última atualização semanal.")
        for name in (MAIN_DB, RAG_DB):
            old = DATA / f"old_{name}"
            fetch_asset(found[name], old)
            upload(backup, old, name)
            old.unlink()
    for name in files:
        upload(rel, DATA / name, replaces=versions[name])
    state["counts"] = counts
    if args.workflow == "official":
        state["last_run"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    left = DATA / "backfill_left.txt"
    if left.exists():
        state["backfill_left"] = int(left.read_text())
    state["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if args.collected:
        state["stamps"] = json.loads(NEW_STAMPS.read_text())
    Path(STATE).write_text(json.dumps(state, indent=1))
    upload(rel, STATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in [("check", check), ("download", download), ("run", run_notebooks), ("store", store), ("publish", publish)]:
        p = commands.add_parser(name)
        p.set_defaults(function=function)
        if name == "run":
            p.add_argument("notebooks", nargs="+")
        if name == "check":
            p.add_argument("workflow", choices=["official", "backfill"])
        if name == "publish":
            p.add_argument("--workflow", choices=["official", "backfill"], default="official")
            p.add_argument("--collected", action="store_true", help="01 and 02 ran: publish procurement.duckdb too")
    args = parser.parse_args()
    args.function(args)
