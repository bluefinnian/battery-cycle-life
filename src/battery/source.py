"""Download the raw data if missing, verify it and write data/SOURCE.md (10.9 GB).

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
    4: "5dcef152110002c7215b2c90",
}
# Size and ETag reported by the server on 2026-12-21. The ETag of a multipart upload is
# the MD5 of the per-part MD5s, so it lets us confirm the download byte for byte.
EXPECTED = {
    1: (3025320241, "9d5b0313ab6fe48338f6c5b0ebe18501-181"),
    2: (2007331155, "e350d061ae571ba32cf16b7962b40a71-120"),
    3: (3236690412, "73fbe6c2e289daa9a42f58605731f7e3-193"),
    4: (2601295745, "8aba93a84a5c353645274b231a3707b0-311"),
}
MIB = 1024 * 1024
PART = {1: 16 * MIB, 2: 16 * MIB, 3: 16 * MIB, 4: 8 * MIB}

FORMATION = RAW / "formation" / "Systematic_Feature_Design_Framework_Formation_main.zip"
FORMATION_URL = f"https://zenodo.org/api/records/14916092/files/{FORMATION.name}/content"
FORMATION_MD5 = "85ee08ccde474242fc20dbc0a7ff4e93"  # published by Zenodo


def download(batch: int) -> None:
    """Fetch one raw file with curl, resuming a partial download. Skips a complete file."""
    path = raw_path(batch)
    if path.exists() and path.stat().st_size == EXPECTED[batch][0]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://data.matr.io/1/api/v1/file/{FILE_IDS[batch]}/download"
    subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(path), url], check=True)


def formation() -> tuple[int, str]:
    """Fetch the formation study's archive if missing, check its MD5, return size and SHA-256."""
    if not FORMATION.exists():
        FORMATION.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fL", "--retry", "5", "-o", str(FORMATION), FORMATION_URL], check=True)
    data = FORMATION.read_bytes()
    if hashlib.md5(data).hexdigest() != FORMATION_MD5:
        raise SystemExit(f"{FORMATION.name}: checksum does not match Zenodo's; delete it and rerun")
    return len(data), hashlib.sha256(data).hexdigest()


def digest(batch: int) -> tuple[int, str, str]:
    """Return (size, SHA-256, multipart ETag) for one raw file."""
    sha, parts, size = hashlib.sha256(), [], 0
    with open(raw_path(batch), "rb") as fh:
        while chunk := fh.read(PART[batch]):
            sha.update(chunk)
            parts.append(hashlib.md5(chunk).digest())
            size += len(chunk)
    return size, sha.hexdigest(), f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}"


def main() -> None:
    for batch in FILE_IDS:
        download(batch)
    # hashlib releases the GIL on large buffers, so threads hash the files side by side.
    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(FILE_IDS, pool.map(digest, FILE_IDS)))
    rows = []
    for b, (size, sha, etag) in found.items():
        if (size, etag) != EXPECTED[b]:
            raise SystemExit(f"{raw_path(b).name}: got {size}, {etag}; expected {EXPECTED[b]}")
        rows.append(f"| [`{raw_path(b).name}`](https://data.matr.io/1/api/v1/file/{FILE_IDS[b]}/download) "
                    f"| {size:,} | `{sha}` |")
    size, sha = formation()
    text = "\n".join([
        "# Data source", "",
        "Project page: https://data.matr.io/1/projects/5c48dd2bc625d700019f3204  ",
        "Downloaded 2026-12-21 (the 2019-01-24 file on 2026-12-22) into `data/raw/`. Raw data is not committed.", "",
        "| File | Bytes | SHA-256 |", "|---|---|---|", *rows, "",
        "Each file's size and multipart MD5 matched the server's Content-Length and ETag.", "",
        "## Citation", "",
        'Severson, K. A., Attia, P. M., et al. "Data-driven prediction of battery cycle life',
        'before capacity degradation." *Nature Energy* 4, 383-391 (2019).',
        "https://doi.org/10.1038/s41560-019-0356-8", "",
        'The 2019-01-24 batch: Attia, P. M., et al. "Closed-loop optimization of fast-charging',
        'protocols for batteries with machine learning." *Nature* 578, 397-402 (2020).',
        "https://doi.org/10.1038/s41586-020-1994-5", "",
        "## Formation data", "",
        f"[`{FORMATION.name}`](https://doi.org/10.5281/zenodo.14916092), {size:,} bytes, CC BY 4.0,",
        f"SHA-256 `{sha}`. MD5 matched Zenodo's.", "",
        'Experiments: Cui, X., et al. "Data-driven analysis of battery formation reveals the role of',
        'electrode utilization in extending cycle life." *Joule* (2024).',
        "https://doi.org/10.1016/j.joule.2024.07.024  ",
        'Processed table: Rhyu, J., et al. "Systematic feature design for cycle life prediction of',
        'lithium-ion batteries during formation." *Joule* 9, 101884 (2025).', ""])
    (ROOT / "data" / "SOURCE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
