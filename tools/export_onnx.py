"""Export and independently verify the mn04 browser artifact set before promotion.

The graph consumes native mel features; the JS entry owns PCM preprocessing.
Reads: the ordinary EfficientATSession loader/frontend/labels, optional ONNX tools.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from efficientat_infer import EfficientATSession, output_semantics

FILES = ("efficientat-mn04.onnx", "frontend.json", "labels.json", "mids.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(scores, embedding, reference):
    scores, embedding = np.asarray(scores).reshape(-1), np.asarray(embedding).reshape(-1)
    expected, features = reference.scores, reference.embedding
    if scores.shape != (527,) or embedding.shape != (384,):
        raise ValueError("Unexpected ONNX output shape")
    if not np.isfinite(scores).all() or not np.isfinite(embedding).all():
        raise ValueError("Nonfinite ONNX output")
    denominator = float(np.linalg.norm(embedding.astype(float)) * np.linalg.norm(features.astype(float)))
    cosine = float(np.dot(embedding.astype(float), features.astype(float)) / denominator) if denominator else None
    top, native_top = np.argsort(-scores, kind="stable")[:5], np.argsort(-expected, kind="stable")[:5]
    error, feature_error = float(np.max(np.abs(scores - expected))), float(np.max(np.abs(embedding - features)))
    return {
        "score_maxabs": error, "embedding_maxabs": feature_error,
        "embedding_cosine": cosine, "same_top1": bool(top[0] == native_top[0]),
        "same_top5_set": set(top.tolist()) == set(native_top.tolist()),
        "reference_score_peak": float(np.max(np.abs(expected))),
        "reference_embedding_peak": float(np.max(np.abs(features))),
        "pass": error <= 1e-4 and feature_error <= 1e-3 and cosine is not None
        and cosine >= 0.99999 and top[0] == native_top[0] and set(top) == set(native_top),
    }


class Export(torch.nn.Module):
    """Separate export copy; never the comparison reference."""

    def __init__(self, checkpoint_dir=None):
        super().__init__()
        session = EfficientATSession("mn04", device="cpu", checkpoint_dir=checkpoint_dir).load()
        self.net = session._model

    def forward(self, mel):
        logits, features = self.net(mel.unsqueeze(0))
        return torch.sigmoid(logits.float()), features.float()


def export_graph(path, checkpoint_dir=None):
    import onnx

    torch.manual_seed(0)
    model = Export(checkpoint_dir).eval()
    with torch.no_grad():
        torch.onnx.export(
            model, (torch.randn(1, 128, 600),), str(path), opset_version=17, dynamo=False,
            input_names=["mel"], output_names=["scores", "embedding"],
            dynamic_axes={"mel": {2: "frames"}},
        )
    onnx.checker.check_model(str(path))


def frontend_assets(reference):
    front = reference._frontend
    basis = front.mel_basis.numpy()
    return {
        "sample_rate": 32000, "n_fft": 1024, "window": front.window.numpy().tolist(),
        "hop": 320,
        "mel": [[[int(k), float(basis[m, k])] for k in np.flatnonzero(basis[m])] for m in range(128)],
    }


def generated_fixtures():
    """Deterministic nonzero controls plus exact silence; music paths add gates."""
    sr = 32000
    short = None
    for seconds in (0.25, 1, 6):
        t = np.arange(round(sr * seconds), dtype=np.float64) / sr
        notes = sum(np.sin(2 * np.pi * hz * t) for hz in (220, 261.625565, 329.627557, 392))
        pcm = (0.08 * notes * (0.35 + 0.65 * np.sin(np.pi * 2 * t) ** 2)).astype(np.float32)
        if seconds == 0.25:
            short = pcm
        yield f"generated-harmonic-{seconds}s", pcm, None
    yield "generated-harmonic-0.25s-pad10", short, 10
    yield "silence-6s", np.zeros(6 * sr, dtype=np.float32), None


def pcm_fixtures(paths):
    for name, pcm, pad in generated_fixtures():
        yield name, pcm, pad
    for path in paths:
        import soundfile as sf

        pcm, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != 32000 or pcm.shape[1] != 1:
            raise ValueError(f"Verification music must be canonical 32000 Hz mono: {path}")
        yield Path(path).name, pcm[:, 0].copy(), None


def verify_graph(path, reference, fixtures):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if [x.name for x in session.get_inputs()] != ["mel"] or [x.name for x in session.get_outputs()] != ["scores", "embedding"]:
        raise ValueError("ONNX tensor names differ from the browser contract")
    rows = []
    for name, pcm, pad in fixtures:
        native = reference.infer(pcm, sample_rate=32000, pad_to_seconds=pad)
        waveform = torch.from_numpy(pcm.copy()).unsqueeze(0)
        if pad is not None:
            waveform = torch.nn.functional.pad(waveform, (0, round(pad * 32000) - len(pcm)))
        with torch.inference_mode():
            mel = reference._frontend(waveform).numpy()
        scores, embedding = session.run(None, {"mel": mel})
        result = compare(scores, embedding, native)
        # NumPy scalar booleans must not leak into a published JSON receipt.
        result["pass"] = bool(result["pass"])
        row = {"name": name, "samples": len(pcm), "pad_to_seconds": pad,
               "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(), "frames": mel.shape[-1], **result}
        rows.append(row)
        if not result["pass"]:
            raise ValueError(f"ONNX comparison failed on {name}: {json.dumps(row)}")
    return rows


def promote(staging, destination):
    """Expose only a fully verified set; restore the previous set if rename fails."""
    if destination.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    if not destination.exists():
        os.replace(staging, destination)
        return
    if not destination.is_dir():
        raise ValueError("Output must be a directory")
    backup = Path(tempfile.mkdtemp(prefix=".efficientat-old-", dir=destination.parent))
    backup.rmdir()
    os.replace(destination, backup)
    try:
        os.replace(staging, destination)
    except BaseException:
        os.replace(backup, destination)
        raise
    shutil.rmtree(backup)


def run(output, audio=(), *, checkpoint_dir=None, candidate=None):
    import onnx
    import onnxruntime as ort

    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if candidate is not None and output in Path(candidate).resolve().parents:
        raise ValueError("Candidate must be outside the destination")
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=".efficientat-stage-", dir=output.parent) as temporary:
        staging = Path(temporary) / "verified"
        staging.mkdir()
        graph = staging / FILES[0]
        if candidate is None:
            export_graph(graph, checkpoint_dir)
        else:
            shutil.copyfile(candidate, graph)
            onnx.checker.check_model(str(graph))
        with EfficientATSession("mn04", device="cpu", checkpoint_dir=checkpoint_dir) as reference:
            reference.load()
            rows = verify_graph(graph, reference, pcm_fixtures(audio))
            (staging / FILES[1]).write_text(json.dumps(frontend_assets(reference), separators=(",", ":")))
            for name, values in ((FILES[2], reference._labels), (FILES[3], reference._mids)):
                (staging / name).write_text(json.dumps(list(values), indent=2))
            checkpoint = reference.loaded_checkpoint_info()
        repo = Path(__file__).resolve().parents[1]
        receipt = {
            "model": "mn04", "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)),
            "upstream_commit": "a425fdce92572e602a1d5634799bd9f1f2efa806",
            "checkpoint": checkpoint, "opset": 17, "rewrites": [], "semantics": output_semantics("mn04"),
            "contract": {"input": {"name": "mel", "dtype": "float32", "shape": [1, 128, "frames"]},
                         "outputs": [{"name": "scores", "shape": [1, 527]}, {"name": "embedding", "shape": [1, 384]}],
                         "pcm": "mono float32 32000 Hz; frontend in JS; whole-input native pooling"},
            "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                            "onnx": onnx.__version__, "onnxruntime": ort.__version__, "platform": platform.platform(), "threads": 4},
            "gate": {"scores_maxabs": 1e-4, "embedding_maxabs": 1e-3, "embedding_cosine_min": 0.99999,
                     "same_top1": True, "same_top5_set": True},
            "fixtures": rows,
            "files": {name: {"bytes": (staging / name).stat().st_size, "sha256": sha256(staging / name)} for name in FILES},
            "reference": "independently loaded unpatched public EfficientATSession('mn04', device='cpu')",
            "license_basis": "repository MIT and author clarification on EfficientAT issue44; no separate checkpoint LICENSE asserted",
            "license_source": "https://github.com/fschmid56/EfficientAT/issues/44#issuecomment-5576247702",
        }
        (staging / "verification.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        promote(staging, output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory receiving the complete verified artifact set")
    parser.add_argument("audio", nargs="*", type=Path, help="additional canonical 32 kHz mono music files; each adds a gate")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--candidate", type=Path, help="verify/promote existing graph bytes instead of re-exporting")
    args = parser.parse_args()
    receipt = run(args.output, args.audio, checkpoint_dir=args.checkpoint_dir, candidate=args.candidate)
    print(json.dumps({"output": str(args.output), "fixtures": len(receipt["fixtures"]), "files": receipt["files"]}, indent=2))


if __name__ == "__main__":
    main()
