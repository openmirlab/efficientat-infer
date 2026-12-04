"""Protect ONNX numeric gates and verified-directory promotion/refusal.

Actual model checks opt in to tool dependencies and verified cached checkpoints.
Reads: tools/export_onnx.py, original native package, optional source graph fixture.
"""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("efficientat_export", Path(__file__).parents[1] / "tools/export_onnx.py")
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


def test_numeric_gate_distinguishes_real_score_and_embedding_changes():
    reference = SimpleNamespace(scores=np.linspace(0.01, 0.9, 527, dtype=np.float32), embedding=np.ones(384, np.float32))
    assert EXPORT.compare(reference.scores.copy(), reference.embedding.copy(), reference)["pass"]
    assert not EXPORT.compare(reference.scores + 0.01, reference.embedding, reference)["pass"]
    assert not EXPORT.compare(reference.scores, reference.embedding + 0.01, reference)["pass"]
    with pytest.raises(ValueError, match="shape"):
        EXPORT.compare(reference.scores[:3], reference.embedding, reference)


def test_directory_promotion_rolls_back_existing_destination(tmp_path, monkeypatch):
    previous, staging = tmp_path / "current", tmp_path / "staging"
    previous.mkdir()
    staging.mkdir()
    (previous / "sentinel").write_bytes(b"existing verified output")
    (staging / "model").write_bytes(b"candidate")
    real_replace = EXPORT.os.replace

    def fail_candidate(source, destination):
        if Path(source) == staging:
            raise OSError("injected promotion failure")
        return real_replace(source, destination)

    monkeypatch.setattr(EXPORT.os, "replace", fail_candidate)
    with pytest.raises(OSError, match="promotion failure"):
        EXPORT.promote(staging, previous)
    assert (previous / "sentinel").read_bytes() == b"existing verified output"
    assert list(previous.iterdir()) == [previous / "sentinel"]
    assert not list(tmp_path.glob(".efficientat-old-*"))


def test_mutant_graph_is_refused_without_touching_existing_output(tmp_path):
    candidate = os.environ.get("EFFICIENTAT_TEST_ONNX_MODEL")
    if not candidate:
        pytest.skip("set EFFICIENTAT_TEST_ONNX_MODEL for real native/ORT mutant refusal")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import helper, numpy_helper

    model = onnx.load(candidate)
    for node in model.graph.node:
        for i, name in enumerate(node.output):
            if name == "scores":
                node.output[i] = "scores_before_mutation"
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(0.01, dtype=np.float32), "score_error"))
    model.graph.node.append(helper.make_node("Add", ["scores_before_mutation", "score_error"], ["scores"]))
    mutant = tmp_path / "mutant.onnx"
    onnx.save(model, mutant)
    destination = tmp_path / "verified"
    destination.mkdir()
    (destination / "sentinel").write_bytes(b"unchanged existing artifact set")
    with pytest.raises(ValueError, match="comparison failed"):
        EXPORT.run(destination, candidate=mutant)
    assert list(destination.iterdir()) == [destination / "sentinel"]
    assert (destination / "sentinel").read_bytes() == b"unchanged existing artifact set"
    assert not list(tmp_path.glob(".efficientat-stage-*"))
