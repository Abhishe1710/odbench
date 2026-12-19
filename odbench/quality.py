"""Compare a candidate model (e.g. INT8) with a reference model on the same inputs."""
from __future__ import annotations

import numpy as np

from .runtime import create_session, make_inputs


def compare_outputs(reference: np.ndarray, candidate: np.ndarray) -> dict:
    ref = reference.astype(np.float64).reshape(len(reference), -1)
    cand = candidate.astype(np.float64).reshape(len(candidate), -1)
    diff = np.abs(ref - cand)
    denom = np.linalg.norm(ref, axis=1) * np.linalg.norm(cand, axis=1)
    cosine = np.divide((ref * cand).sum(axis=1), denom, out=np.ones(len(ref)), where=denom > 0)
    return {
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "cosine_similarity_min": float(cosine.min()),
        "top1_agreement": float((ref.argmax(axis=1) == cand.argmax(axis=1)).mean()),
    }


def compare_models(reference_path: str, candidate_path: str, samples: int = 256,
                   batch: int = 32, seed: int = 0) -> dict:
    """Run both models on identical random batches and summarise how far they drift."""
    ref_sess, _ = create_session(reference_path, ["CPUExecutionProvider"])
    cand_sess, _ = create_session(candidate_path, ["CPUExecutionProvider"])
    refs, cands = [], []
    done, step = 0, 0
    while done < samples:
        n = min(batch, samples - done)
        feeds = make_inputs(ref_sess, batch=n, seed=seed + step)
        refs.append(ref_sess.run(None, feeds)[0])
        cands.append(cand_sess.run(None, feeds)[0])
        done += n
        step += 1
    return compare_outputs(np.concatenate(refs), np.concatenate(cands))
