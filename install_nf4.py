"""Install the verified release caches under this checkout's local cache keys."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from core.engine import _nf4_cache_key, _source_fingerprint


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.chdir(Path(__file__).resolve().parent)
    base = Path(".nf4_cache")
    manifest = json.loads(Path("release_nf4.json").read_text(encoding="utf8"))
    for entry in manifest:
        meta = entry["metadata"]
        ref = meta["model_ref"]
        model = Path(ref)
        key = _nf4_cache_key(ref, meta["dtype"], tied_embed_nf4=meta["tied_embed_nf4"],
                             ffn_keep_ratio=meta["ffn_keep_ratio"])
        dest = base / key
        source = base / entry["folder"] / "weights.pt"
        print("Checking", ref, flush=True)
        shards = {p.name for p in model.glob("*.safetensors")}
        if shards != {p for p in entry["files"] if p.endswith(".safetensors")}:
            raise SystemExit(f"Unexpected checkpoint layout in {model}")
        meta["fingerprint"] = _source_fingerprint(ref)
        for name, expected in entry["files"].items():
            if digest(model / name) != expected:
                raise SystemExit(f"Checksum mismatch for {model / name}. Check git lfs pull.")
        if dest.exists():
            existing = dest / "meta.json"
            if (existing.is_file() and json.loads(existing.read_text(encoding="utf8")) == meta
                    and digest(dest / "weights.pt") == entry["sha256"]):
                print("Already installed", key)
                continue
            raise SystemExit(f"Existing cache differs. Move {dest} aside to install this release.")
        with TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / key
            stage.mkdir()
            weights = stage / "weights.pt"
            shutil.copyfile(source, weights)
            if digest(weights) != entry["sha256"]:
                raise SystemExit(f"Checksum mismatch for {source}. Check git lfs pull.")
            (stage / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
            stage.rename(dest)
        print("Installed", key, flush=True)


if __name__ == "__main__":
    main()
