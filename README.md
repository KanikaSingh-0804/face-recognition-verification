# Face Recognition: Verification and Gallery Identification

> Work in progress: an end-to-end learning and portfolio project.

## Problem
An end-to-end face verification and identification system. It decides whether two face images belong to the same person (1:1), and matches a face against a small gallery of consenting enrolled users while rejecting unknown faces (1:N). It uses a pretrained face-embedding model with cosine-similarity matching, evaluated on the public LFW benchmark and a consented personal gallery.

## Success metrics
| Metric | Target |
|---|---|
| LFW pairs accuracy (10-fold) | ≥ 98.5% |
| TAR @ FAR = 1% (LFW) | ≥ 97% |
| Gallery top-1 accuracy | ≥ 95% |
| Unknown-face rejection | ≥ 90% |
| Latency per image on CPU | < 1 s |

## Scope
- **In scope:** verification, small-gallery identification with unknown rejection, honest error and bias analysis.
- **Out of scope:** surveillance or CCTV use, scraped or social-media photos, emotion/age/gender inference, claims of production-grade security.

## Data and privacy
- Public research data (LFW) and photos of people who gave written consent only.
- Personal photos and their embeddings are never committed to this repository.

## Repository layout
    data/        local only, git-ignored
    notebooks/   exploration, EDA, evaluation
    src/         reusable code (detect, embed, match)
    app/         demo UI and API
    tests/       automated tests
    docs/        figures for this README

## Setup (Windows)
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements-dev.txt

 **Phase 1 — Environment.** Local development in VS Code with Python 3.11 in a project virtual environment. Runtime dependencies are pinned in `requirements.txt` (NumPy, OpenCV headless, Pillow, Matplotlib, pandas); development tools are in `requirements-dev.txt` (ipykernel, nbstripout). Privacy safeguards: `data/`, all image formats and embedding/model files are git-ignored, and `nbstripout` strips notebook outputs on every commit, so personal photos cannot reach the repository. Reusable code lives in `src/` and is imported by notebooks; the first helper, `load_rgb`, raises a clea r error for unreadable files instead of failing silently.