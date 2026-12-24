"""Search the public BrainRosetta catalog and check individual dataset availability."""
from __future__ import annotations

import json
import re
from http.client import HTTPException
from urllib.parse import quote
from urllib.request import Request, urlopen

_SITE = "https://brainrosetta.baai.ac.cn"
_SEARCH = _SITE + "/api/dataset/public/search/v2/getAllDataset"


def _request(request):
    try:
        with urlopen(request, timeout=15) as response:
            body = json.load(response)
    except (OSError, HTTPException) as exc:
        raise ValueError(f"BrainRosetta catalog request failed: {exc}") from exc
    except ValueError as exc:
        raise ValueError("BrainRosetta returned invalid JSON.") from exc
    if not isinstance(body, dict) or body.get("ok") is not True or body.get("code") != 0:
        raise ValueError("BrainRosetta did not return a successful catalog response.")
    return body.get("data")


def _page(query, offset, limit):
    payload = {"offset": offset, "limit": limit}
    if query:
        payload["datasetName"] = query
    request = Request(_SEARCH, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    data = _request(request)
    if not isinstance(data, dict) or type(data.get("total")) is not int or data["total"] < 0:
        raise ValueError("Invalid BrainRosetta catalog total.")
    rows, total = data.get("list"), data["total"]
    if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
            or len(rows) > min(limit, max(0, total - offset)) or (not rows and offset < total)):
        raise ValueError(f"Inconsistent BrainRosetta catalog page at offset {offset}.")
    return total, rows


def _dataset(row):
    key = str(row.get("datasetId"))
    if not re.fullmatch("[0-9]+", key):
        raise ValueError("Expected a numeric BrainRosetta datasetId.")
    name, uri = row.get("datasetName"), row.get("uriName")
    if not all(isinstance(s, str) and s.strip() for s in (name, uri)) or uri in (".", ".."):
        raise ValueError(f"Invalid datasetName or uriName for BrainRosetta dataset {key}.")
    tags = row.get("tags") or []
    if not isinstance(tags, list):
        raise ValueError(f"Invalid BrainRosetta tags for dataset {key}.")
    kind = str(row.get("datasetType"))
    if "Request Access" in tags or kind == "3":
        access = "Request Access"
    elif "Open Access" in tags or kind == "1":
        access = "Open Access"
    else:
        access = "Unknown"
    return {
        "dataset_id": key, "dataset_name": name, "uri_name": uri, "access": access,
        "detail_url": f"{_SITE}/dataset/{quote(uri, safe='')}",
        "download_command": f"brainrosetta download --dataset {key} --save-path ~/Downloads/brainrosetta",
    }


def dataset_detail(uri_name: str) -> dict:
    if not isinstance(uri_name, str) or not uri_name.strip():
        raise ValueError("Supply uri_name from a BrainRosetta search result.")
    uri = quote(uri_name, safe="")
    row = _request(Request(f"{_SITE}/api/dataset/auth/apply/v2/getDetail?uriName={uri}"))
    if not isinstance(row, dict) or row.get("uriName") != uri_name:
        raise ValueError("No matching BrainRosetta dataset. Check uri_name against the catalog.")
    result = _dataset(row)
    ready = row.get("dataReady")
    result.update(data_ready=bool(ready) if ready in (0, 1) else None, license=row.get("license"),
                  modality=row.get("modality"), reported_bytes=row.get("totalSizeByte"),
                  preview_url=result["detail_url"] + "?tab=preview")
    if not result["data_ready"]:
        result.pop("download_command")
    return result


def search_brainrosetta_datasets(query: str = "", *, offset: int = 0, limit: int = 20,
                                 uri_name: str | None = None) -> dict:
    """Rank names before profile matches, or check the platform status of one exact URI."""
    if not isinstance(query, str):
        raise ValueError("Use a string for the BrainRosetta query.")
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("Use a nonnegative offset and a limit of 1 to 200.")
    query = query.strip()
    if uri_name is not None:
        if query or offset:
            raise ValueError("Use uri_name alone to get one dataset's details.")
        datasets = [dataset_detail(uri_name)]
        total = 1
    elif not query:
        total, rows = _page("", offset, limit)
        datasets = [_dataset(row) for row in rows]
    else:
        # Profiles also match arbitrary substrings (e.g. "NSD" in "AllenSDK").
        # Preserve meaningful profile hits but rank all names ahead of them.
        def normalize(text):
            return re.sub(r"[-_\s]+", " ", text.casefold())

        needle = normalize(query)
        word = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")
        exact, words, partial, profiles = [], [], [], []
        seen = set()
        cursor = 0
        keyword = query.replace(" ", "_")
        while True:
            count, rows = _page(keyword, cursor, 200)
            if not cursor and not count and keyword != query:
                keyword = query
                continue
            for row in rows:
                dataset = _dataset(row)
                if dataset["dataset_id"] in seen:
                    raise ValueError("Duplicate BrainRosetta datasetId across search results.")
                seen.add(dataset["dataset_id"])
                names = [normalize(dataset[key]) for key in ("dataset_name", "uri_name")]
                dataset["match"] = "name_or_uri"
                if needle in names:
                    exact.append(dataset)
                elif any(word.search(name) for name in names):
                    words.append(dataset)
                elif any(needle in name for name in names):
                    partial.append(dataset)
                elif isinstance(row.get("profiles"), str) and word.search(normalize(row["profiles"])):
                    dataset["match"] = "profile"
                    profiles.append(dataset)
            cursor += len(rows)
            if cursor >= count:
                break
        matches = exact + words + partial + profiles
        total = len(matches)
        datasets = matches[offset:offset + limit]
    end = offset + len(datasets)
    report = dict(status="ok", query=query, offset=offset, limit=limit, total=total,
                  next_offset=end if end < total else None, datasets=datasets)
    if query:
        report["catalog_total"] = count
        if not total:
            report["hint"] = "Try a shorter dataset name, acronym or profile keyword."
    if uri_name and datasets[0]["data_ready"]:
        report["download_setup"] = {
            "instructions": (
                f"Register at {_SITE}/home. Check access on the dataset page. For Request Access, "
                "apply and wait for approval. "
                "Use download_brainrosetta_dataset over stdio with uri_name and a new output_dir. "
                "Keep keys out of chat and tool inputs."
            ),
        }
    return report
