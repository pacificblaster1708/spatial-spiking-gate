"""Read only two verified HDF5 members from the official ScanObjectNN archive."""
import io
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request
import zipfile

from benchmark_data import SCAN, SCANS, fingerprint

# Uncompressed lengths and CRC32 as published in the central directory.
MEMBERS = {
    "objbg": ((50443215, 0xC950D3CD), (12422262, 0x4F95DB4B)),
    "objonly": ((48802404, 0xFAF87C25), (11984556, 0x78ED508A)),
    "pb": ((253395628, 0x2CFC0B5C), (63029147, 0x00FCF952)),
}


# SHA-256 of each training and test file, including previously extracted files.
SHA = {
    "objbg": ("d334dd3e44556606b0c38560a6a2ed6b191c2e2fe6588f22e3f154d5cbdf3cb1",
              "4465e207202fe9375e3c58d2e13bf44bddc1baa1fcb6b123b82f99e55353e22e"),
    "objonly": ("d7f8535f7329b35716e06574e0b490e7e442fc1583620daf31594508920e344e",
                "b7176ebd4b8f2218c8cca84b59617d96f5145d864924cc930b36eaf55931c9e1"),
    "pb": ("bd1ebda43155b112fac0ec9335723e66c4885449022002a2a8d370b56376eed5",
           "f23822ee2f1e1d18331e91334d74adb10c8718d72d503bfa76ebe0a9348a7ea1"),
}


class RemoteArchive(io.RawIOBase):
    """Seekable HTTP range reader. A server ignoring Range must not stream the entire ZIP."""
    def __init__(self):
        super().__init__()
        self.url, self.size, _ = SCAN
        self.offset = 0
        self.start = 0
        self.block = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        new = (0, self.offset, self.size)[whence] + offset
        if new < 0:
            raise ValueError("Negative archive position")
        self.offset = new
        return new

    def read(self, n=-1):
        p = self.offset
        n = self.size - p if n < 0 else min(n, self.size - p)
        if n <= 0:
            return b""
        if n > 32 * 1024**2:
            raise ValueError("Unexpectedly large archive read")
        if not self.start <= p <= self.start + len(self.block) - n:
            end = min(self.size, p + max(n, 8 * 1024**2)) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={p}-{end}",
                                                           "Accept-Encoding": "identity"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=150) as r:
                        if r.status != 206 or r.headers.get("Content-Range") != f"bytes {p}-{end}/{self.size}":
                            raise ValueError("No correct HTTP range response. Supply --scan-zip instead.")
                        block = r.read(end - p + 2)
                        if len(block) != end - p + 1:
                            raise OSError("Invalid HTTP range length")
                    self.start, self.block = p, block
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        self.offset += n
        return self.block[p-self.start:p-self.start+n]


def scan_sources(data, key, download=False, archive=None):
    folder, variant = SCANS[key]
    suffix = "_objectdataset" + ("_augmentedrot_scale75" if variant == "pb" else "") + ".h5"
    members = [f"h5_files/{folder}/{s}{suffix}" for s in ("training", "test")]
    raw = Path(data) / "raw"
    files = [raw / m for m in members]
    for p, expected in zip(files, SHA[key]):
        if p.is_file() and fingerprint(p) != expected:
            raise ValueError(f"Unexpected SHA-256 for {p}. Preserve it and use a clean --data root.")
    if all(p.is_file() for p in files):
        return files
    path = Path(archive) if archive else raw / "h5_files.zip"
    if path.is_file():
        source = path
    elif download and not archive:
        source = RemoteArchive()
    else:
        raise FileNotFoundError(
            f"Need {files[0]} and {files[1]}, or {path}. Use --download for the two official "
            "ZIP members or --scan-zip /path/to/h5_files.zip. A normalized NPZ cannot recover raw XYZ.")
    with zipfile.ZipFile(source) as z:
        for name, dest, check, expected in zip(members, files, MEMBERS[key], SHA[key]):
            if dest.is_file():
                continue
            member = z.getinfo(name)
            if (member.file_size, member.CRC) != check:
                raise ValueError(f"Archive differs from the verified release for {name}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            print("Reading", name, flush=True)
            tmp = None
            try:
                with z.open(member) as src, tempfile.NamedTemporaryFile(
                        dir=dest.parent, suffix=".partial", delete=False) as dst:
                    tmp = Path(dst.name)
                    shutil.copyfileobj(src, dst, length=1024**2)  # zipfile also checks the CRC at EOF.
                if tmp.stat().st_size != member.file_size:
                    raise IOError(f"Incomplete member {name}")
                if fingerprint(tmp) != expected:
                    raise ValueError(f"Unexpected SHA-256 for {name}")
                os.replace(tmp, dest)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
    return files

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data7"))
    p.add_argument("--datasets", nargs="+", choices=SCANS, default=["objbg"])
    p.add_argument("--scan-zip", type=Path)
    a = p.parse_args()
    for key in a.datasets:
        files = scan_sources(a.data, key, download=True, archive=a.scan_zip)
        print("Verified SHA-256", key, *files, flush=True)


if __name__ == "__main__":
    main()
