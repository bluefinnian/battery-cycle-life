"""Download the raw data if missing, verify it and write data/SOURCE.md (10.9 GB).

Run:  python -m battery.source
"""
from __future__ import annotations

import hashlib
import io
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.parse import quote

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


AGING = RAW / "lgm50t"  # measured aging of the cell type that the design simulations describe
AGING_ZIPS = [f"Expt {x}.zip" for x in ("1 - Si-based Degradation", "3 - Cathode Degradation and Li-Plating",
                                       "4 - Drive Cycle Aging (Control)", "5 - Standard Cycle Aging (Control)")]
AGING_GLOB = "Expt [1345] - *Processed Data.csv"
AGING_FILES, AGING_SHA256 = 34, "b32d032e3ad4b105946085001b68af037cdc20db4843b67b4548cc326afa4a15"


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


class Remote(io.RawIOBase):
    """Read-only view of a web file through range requests, to take small files out of a huge zip."""

    BLOCK = MIB

    def __init__(self, url: str):
        head = subprocess.run(["curl", "-fsL", "-r", "0-0", "-D", "-", "-o", "/dev/null", url], check=True, capture_output=True, text=True)
        self.url, self.pos, self.blocks = url, 0, {}
        self.size = int(next(x for x in head.stdout.splitlines() if x.lower().startswith("content-range")).split("/")[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n < 0 else min(self.pos + n, self.size)
        out = b""
        while self.pos < end:
            k, skip = divmod(self.pos, self.BLOCK)
            if k not in self.blocks:
                span = f"{k * self.BLOCK}-{min((k + 1) * self.BLOCK, self.size) - 1}"
                self.blocks[k] = subprocess.run(["curl", "-fsL", "--retry", "5", "-r", span, self.url], check=True, capture_output=True).stdout
            piece = self.blocks[k][skip:skip + end - self.pos]
            if not piece:
                raise OSError(f"{self.url}: empty reply")
            out += piece
            self.pos += len(piece)
        return out


def aging() -> tuple[int, int, str]:
    """Fetch the LG M50T summary tables if missing (4 MB out of 49 GB) and check them.

    Returns the number of files, their total size and one SHA-256 over all names and contents.
    """
    if len(list(AGING.glob(AGING_GLOB))) < AGING_FILES:
        AGING.mkdir(parents=True, exist_ok=True)
        for name in AGING_ZIPS:
            with zipfile.ZipFile(Remote(f"https://zenodo.org/api/records/10637534/files/{quote(name)}/content")) as z:
                for f in z.infolist():
                    if f.filename.endswith("Processed Data.csv"):
                        (AGING / PurePosixPath(f.filename).name).write_bytes(z.read(f))
    files = sorted(AGING.glob(AGING_GLOB))
    sha = hashlib.sha256()
    for f in files:
        sha.update(f.name.encode() + b"\0" + f.read_bytes())
    if (len(files), sha.hexdigest()) != (AGING_FILES, AGING_SHA256):
        raise SystemExit(f"{AGING}: files do not match the ones used here; delete the folder and rerun")
    return len(files), sum(f.stat().st_size for f in files), sha.hexdigest()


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
    aging_files, aging_bytes, aging_sha = aging()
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
        'lithium-ion batteries during formation." *Joule* 9, 101884 (2025).', "",
        "## LG M50T aging data", "",
        "[Zenodo 10637534](https://doi.org/10.5281/zenodo.10637534), CC BY 4.0. Only the summary tables of Experiments 1, 3, 4",
        f"and 5 are read out of the 43 GB of archives: {aging_files} files, {aging_bytes:,} bytes, downloaded 2026-12-22.",
        f"SHA-256 over all names and contents: `{aging_sha}`.", "",
        'Kirkaldy, N., et al. "Lithium-ion battery degradation: Comprehensive cycle ageing data and analysis for',
        'commercial 21700 cells." *J. Power Sources* 603, 234185 (2024). https://doi.org/10.1016/j.jpowsour.2024.234185', ""])
    (ROOT / "data" / "SOURCE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
