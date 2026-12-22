"""Download the raw data if missing, verify it and write data/SOURCE.md (8.3 GB).

Run:  python -m battery.source
"""
from __future__ import annotations

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor

from battery.load import RAW, ROOT, raw_path

FILE_IDS = {
    1: "5c86c0b5fa2ede00015ddf66",
    2: "5c86bf13fa2ede00015ddd82",
    3: "5c86bd64fa2ede00015ddbb2",
}
# Size and ETag reported by the server on 2026-12-21. The ETag of a multipart upload is
# the MD5 of the per-part MD5s, so it lets us confirm the download byte for byte.
EXPECTED = {
    1: (3025320241, "9d5b0313ab6fe48338f6c5b0ebe18501-181"),
    2: (2007331155, "e350d061ae571ba32cf16b7962b40a71-120"),
    3: (3236690412, "73fbe6c2e289daa9a42f58605731f7e3-193"),
}
PART = 16 * 1024 * 1024


def download(batch: int) -> None:
    """Fetch one raw file with curl, resuming a partial download. Skips a complete file."""
    path = raw_path(batch)
    if path.exists() and path.stat().st_size == EXPECTED[batch][0]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://data.matr.io/1/api/v1/file/{FILE_IDS[batch]}/download"
    subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(path), url], check=True)


def digest(batch: int) -> tuple[int, str, str]:
    """Return (size, SHA-256, multipart ETag) for one raw file."""
    sha, parts, size = hashlib.sha256(), [], 0
    with open(raw_path(batch), "rb") as fh:
        while chunk := fh.read(PART):
            sha.update(chunk)
            parts.append(hashlib.md5(chunk).digest())
            size += len(chunk)
    return size, sha.hexdigest(), f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}"


def main() -> None:
    for batch in FILE_IDS:
        download(batch)
    # hashlib releases the GIL on large buffers, so threads hash the files side by side.
    with ThreadPoolExecutor(3) as pool:
        found = dict(zip((1, 2, 3), pool.map(digest, (1, 2, 3))))
    rows = []
    for b, (size, sha, etag) in found.items():
        if (size, etag) != EXPECTED[b]:
            raise SystemExit(f"{raw_path(b).name}: got {size}, {etag}; expected {EXPECTED[b]}")
        rows.append(f"| [`{raw_path(b).name}`](https://data.matr.io/1/api/v1/file/{FILE_IDS[b]}/download) "
                    f"| {size:,} | `{sha}` |")
    text = "\n".join([
        "# Data source", "",
        "Project page: https://data.matr.io/1/projects/5c48dd2bc625d700019f3204  ",
        "Downloaded 2026-12-21 into `data/raw/`. Raw data is not committed.", "",
        "| File | Bytes | SHA-256 |", "|---|---|---|", *rows, "",
        "Each file's size and multipart MD5 matched the server's Content-Length and ETag.", "",
        "## Citation", "",
        'Severson, K. A., Attia, P. M., et al. "Data-driven prediction of battery cycle life',
        'before capacity degradation." *Nature Energy* 4, 383-391 (2019).',
        "https://doi.org/10.1038/s41560-019-0356-8", ""])
    (ROOT / "data" / "SOURCE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
