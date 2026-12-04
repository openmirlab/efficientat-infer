"""Capture independent native mn04 references on licensed local music fixtures.

This development-only tool writes generated PCM and reference outputs outside Git.
Reads: original package session, source OGG files, SciPy conversion and SoundFile.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from efficientat_infer import EfficientATSession

SOURCES = [
    ("orchestra", "Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).hq.ogg", "8e93ff0182a93168b15346c497b164cb49d2a97bf1e987a1149ea579e914532e"),
    ("song", "Karissa_Hobbs_-_Lets_Go_Fishin.ogg", "27b3667c396c1831511aa3c415fcf582b6e8be560cafb844c5b67b76b72c1cb3"),
]


def capture(fixture_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    audios, sources = {}, []
    for label, filename, expected_sha in SOURCES:
        path = fixture_dir / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha:
            raise ValueError("Licensed source identity changed: " + filename)
        pcm, sr = sf.read(path, dtype="float32", always_2d=True)
        pcm = pcm.mean(axis=1)
        if sr != 32000:
            divisor = math.gcd(sr, 32000)
            pcm = resample_poly(pcm, 32000 // divisor, sr // divisor).astype(np.float32)
        audios[label] = pcm
        sources.append({"name": label, "filename": filename, "sha256": digest,
                        "url": "https://librosa.org/data/audio/" + filename,
                        "license_url": "https://librosa.org/data/audio/" + filename.replace(".hq.ogg", ".txt").replace(".ogg", ".txt")})
    cases = [(f"{label}-{n}s", pcm[:n * 32000], None) for label, pcm in audios.items() for n in (6, 12, 36)]
    song = audios["song"]
    cases += [
        ("silence-6s", np.zeros(6 * 32000, np.float32), None),
        ("song-6s-plus-2s-silence", np.concatenate([song[:6 * 32000], np.zeros(2 * 32000, np.float32)]), None),
        ("song-6.013s", song[:round(6.013 * 32000)], None),
        ("song-quiet-6s", song[:6 * 32000] * np.float32(1e-5), None),
        ("song-0.25s", song[:8000], None), ("song-1s", song[:32000], None),
        ("song-0.25s-pad-10s", song[:8000], 10),
        ("song-repeat-300s", np.resize(song[:36 * 32000], 300 * 32000), None),
    ]
    torch.set_num_threads(4)
    manifest = {"reference": "fresh unpatched public EfficientATSession mn04, CPU, four threads", "sources": sources, "cases": []}
    with EfficientATSession("mn04", device="cpu") as session:
        session.load()
        manifest["checkpoint"] = session.loaded_checkpoint_info()
        manifest["torch_version"] = torch.__version__
        manifest["numpy_version"] = np.__version__
        for name, pcm, pad in cases:
            pcm = np.ascontiguousarray(pcm, dtype="<f4")
            pcm.tofile(output / (name + ".pcm"))
            reference = session.infer(pcm, sample_rate=32000, pad_to_seconds=pad)
            manifest["cases"].append({"name": name, "file": name + ".pcm", "sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
                                      "samples": len(pcm), "padToSeconds": pad,
                                      "scores": reference.scores.tolist(), "embedding": reference.embedding.tolist()})
    (output / "reference.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(json.dumps({"fixtures": len(cases), "output": str(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture(args.fixture_dir, args.output)
