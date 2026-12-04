"""Download and verify the official IS2RE archive, extracting the comparison splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time


URL = "https://dl.fbaipublicfiles.com/opencatalystproject/data/is2res_train_val_test_lmdbs.tar.gz"
MD5 = "cfc04dd2f87b4102ab2f607240d25fb1"
SIZE = 8593151089


def download(archive, proxy, workers):
    parts = archive.parent / "download_parts"
    parts.mkdir(exist_ok=True)
    chunk_size = 64 * 1024 * 1024
    ranges = [(i, start, min(start + chunk_size, SIZE) - 1)
              for i, start in enumerate(range(0, SIZE, chunk_size))]

    def fetch(item):
        index, start, end = item
        target = parts / ("%04d.part" % index)
        expected = end - start + 1
        if target.exists() and target.stat().st_size == expected:
            return index
        temporary = target.with_suffix(".partial")
        piece = target.with_suffix(".piece")
        headers = target.with_suffix(".headers")
        if temporary.exists() and temporary.stat().st_size > expected:
            temporary.write_bytes(b"")
        for attempt in range(12):
            offset = temporary.stat().st_size if temporary.exists() else 0
            if offset == expected:
                temporary.replace(target)
                return index
            piece.write_bytes(b"")
            headers.write_text("")
            cmd = ["curl", "-L", "--fail", "--silent", "--show-error",
                   "--connect-timeout", "30", "--max-time", "900",
                   "--speed-limit", "10240", "--speed-time", "30",
                   "--range", "%d-%d" % (start + offset, end),
                   "--output", str(piece), "--dump-header", str(headers),
                   "--write-out", "%{http_code}"]
            if proxy:
                cmd += ["--proxy", proxy]
            response = subprocess.run(cmd + [URL], capture_output=True, text=True)
            ranges = re.findall(r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)",
                                headers.read_text(errors="replace"), re.IGNORECASE)
            valid_range = ranges and tuple(map(int, ranges[-1])) == (start + offset, end, SIZE)
            if valid_range and piece.stat().st_size <= expected - offset:
                with piece.open("rb") as incoming, temporary.open("ab") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 16 * 1024 * 1024)
                piece.write_bytes(b"")
            if temporary.exists() and temporary.stat().st_size == expected:
                temporary.replace(target)
                return index
            print("Retrying chunk", index, "attempt", attempt + 1,
                  "curl status", response.returncode, response.stderr[-180:], flush=True)
            time.sleep(min(3 * (attempt + 1), 30))
        raise RuntimeError("Could not download and verify chunk %d" % index)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        completed = 0
        for future in as_completed([pool.submit(fetch, item) for item in ranges]):
            try:
                index = future.result()
            except Exception as error:
                print("Chunk download failed:", repr(error), flush=True)
                raise
            completed += 1
            print("Downloaded chunk", index, "completed", completed, "/", len(ranges), flush=True)
    temporary = archive.with_suffix(".assembling")
    with temporary.open("wb") as outgoing:
        for index, _, _ in ranges:
            with (parts / ("%04d.part" % index)).open("rb") as incoming:
                shutil.copyfileobj(incoming, outgoing, 16 * 1024 * 1024)
    temporary.replace(archive)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--proxy", default="")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive = args.data_dir / "is2res_train_val_test_lmdbs.tar.gz"
    verified = args.data_dir / "archive_verified.json"
    if not verified.exists():
        print("Downloading official OC20 IS2RE archive", flush=True)
        if not archive.exists() or archive.stat().st_size != SIZE:
            download(archive, args.proxy, args.workers)
        digest = hashlib.md5()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != MD5:
            raise RuntimeError("Official archive MD5 mismatch: " + digest.hexdigest())
        verified.write_text(json.dumps({"url": URL, "md5": MD5, "bytes": archive.stat().st_size}))
        print("Official archive checksum verified", flush=True)

    destination = args.data_dir / "is2re"
    destination.mkdir(exist_ok=True)
    extracted = []
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError("Unexpected archive path: " + member.name)
            name = member.name.lower()
            selected = any(s in name for s in ("100k", "val_id", "val_ood_ads", "val_ood_cat", "val_ood_both", "readme"))
            if not selected or not member.isfile():
                continue
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == member.size:
                extracted.append(str(target))
                continue
            print("Extracting", member.name, "bytes", member.size, flush=True)
            temporary = target.with_suffix(target.suffix + ".partial")
            with source.extractfile(member) as incoming, temporary.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=16 * 1024 * 1024)
            temporary.replace(target)
            extracted.append(str(target))
    manifest = {"source": URL, "md5": MD5, "files": extracted, "completed_at": time.time()}
    (args.data_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Data ready:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
