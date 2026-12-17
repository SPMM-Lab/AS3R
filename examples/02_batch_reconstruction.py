"""
AS3R Batch Reconstruction Example
==================================

Batch processing of multiple AFM-SEM pairs.

Workflow:
1. Load AFM and SEM paths.
2. Load corresponding landmark JSON.
3. Perform AFM-SEM registration.
4. Reconstruct AFM 3D surface.
5. Map SEM texture onto AFM surface.
6. Save individual results and batch summary.
"""

from __future__ import annotations

import json

from datetime import datetime
from pathlib import Path

from as3r import (
    register_pair,
    reconstruct_pair,
)


# =====================================================
# 1. User Configuration
# =====================================================

DATA_ROOT = Path(
    "/workspace/storage/data/dataset"
)

LANDMARK_ROOT = Path(
    "/workspace/storage/processed/landmarks"
)

OUTPUT_ROOT = Path(
    "/workspace/storage/outputs/as3r_batch"
)

FORWARD_SCAN_HALF = "first"


# =====================================================
# 2. Dataset Configuration
# =====================================================

SAMPLES = [

    {
        "id": "sample_001",

        "afm": DATA_ROOT / "sample_001/afm.txt",

        "sem": DATA_ROOT / "sample_001/sem.csv",

        "landmarks": (
            LANDMARK_ROOT
            / "sample_001/landmarks.json"
        ),
    },

    {
        "id": "sample_002",

        "afm": DATA_ROOT / "sample_002/afm.txt",

        "sem": DATA_ROOT / "sample_002/sem.csv",

        "landmarks": (
            LANDMARK_ROOT
            / "sample_002/landmarks.json"
        ),
    },

    {
        "id": "sample_003",

        "afm": DATA_ROOT / "sample_003/afm.txt",

        "sem": DATA_ROOT / "sample_003/sem.csv",

        "landmarks": (
            LANDMARK_ROOT
            / "sample_003/landmarks.json"
        ),
    },

]


# =====================================================
# 3. Process One Sample
# =====================================================

def process_sample(
    sample: dict,
    batch_dir: Path,
) -> dict:

    sample_id = sample["id"]

    print("\n" + "=" * 60)

    print(f"Processing {sample_id}")

    print("=" * 60)

    # ---------------------------------------------
    # 1. Validate input files
    # ---------------------------------------------

    for key in ("afm", "sem", "landmarks"):

        path = Path(sample[key])

        if not path.is_file():

            raise FileNotFoundError(
                f"{key} file not found: {path}"
            )

    sample_dir = batch_dir / sample_id

    registration_dir = (
        sample_dir / "registration"
    )

    reconstruction_dir = (
        sample_dir / "reconstruction"
    )

    # ---------------------------------------------
    # 2. Registration
    # ---------------------------------------------

    print("\nRunning registration...")

    registration = register_pair(

        afm_path=sample["afm"],

        sem_path=sample["sem"],

        landmarks=sample["landmarks"],

        output_dir=registration_dir,

        forward_scan_only=True,

        forward_scan_half=FORWARD_SCAN_HALF,

    )

    print("Registration completed.")

    print("Inliers:",
          registration.metadata.get("num_inliers"))

    # ---------------------------------------------
    # 3. 3D Reconstruction and Texture Fusion
    # ---------------------------------------------

    print("\nRunning reconstruction...")

    reconstruction = reconstruct_pair(

        afm_path=sample["afm"],

        sem_path=sample["sem"],

        transform=registration.transform,

        output_dir=reconstruction_dir,

        forward_scan_only=True,

        forward_scan_half=FORWARD_SCAN_HALF,

    )

    print("Reconstruction completed.")

    # ---------------------------------------------
    # 4. Collect Results
    # ---------------------------------------------

    result = {

        "sample_id": sample_id,

        "status": "success",

        "num_inliers": registration.metadata.get(
            "num_inliers"
        ),

        "afm_vertices": (
            reconstruction.afm_vertex_count
        ),

        "textured_vertices": (
            reconstruction.textured_vertex_count
        ),

        "texture_coverage": (
            reconstruction.texture_coverage
        ),

        "registration_output": str(
            registration.output_dir
        ),

        "reconstruction_output": str(
            reconstruction.output_dir
        ),

    }

    print("\nSample completed:", sample_id)

    print(
        "Texture coverage:",
        f"{reconstruction.texture_coverage:.2%}",
    )

    return result


# =====================================================
# 4. Batch Processing
# =====================================================

def run_batch():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    batch_dir = (
        OUTPUT_ROOT
        / f"batch_{timestamp}"
    )

    batch_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("=" * 60)

    print("AS3R Batch Reconstruction")

    print("=" * 60)

    print("\nTotal samples:", len(SAMPLES))

    print("Output directory:", batch_dir)

    results = []

    for index, sample in enumerate(SAMPLES, start=1):

        print(
            f"\n[{index}/{len(SAMPLES)}]"
        )

        try:

            result = process_sample(
                sample,
                batch_dir,
            )

        except Exception as error:

            print(
                f"\nFailed: {sample['id']}"
            )

            print(error)

            result = {

                "sample_id": sample["id"],

                "status": "failed",

                "error": str(error),

            }

        results.append(result)

    # ---------------------------------------------
    # 5. Save Batch Summary
    # ---------------------------------------------

    summary = {

        "project": "AS3R",

        "experiment_time": datetime.now().isoformat(),

        "total_samples": len(SAMPLES),

        "successful": sum(
            item["status"] == "success"
            for item in results
        ),

        "failed": sum(
            item["status"] == "failed"
            for item in results
        ),

        "results": results,

    }

    summary_path = (
        batch_dir / "batch_summary.json"
    )

    summary_path.write_text(

        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        ),

        encoding="utf-8",

    )

    # ---------------------------------------------
    # 6. Print Summary
    # ---------------------------------------------

    print("\n" + "=" * 60)

    print("AS3R BATCH PROCESSING COMPLETED")

    print("=" * 60)

    print("Total:", summary["total_samples"])

    print("Successful:", summary["successful"])

    print("Failed:", summary["failed"])

    print("\nResults saved to:")

    print(batch_dir)

    print("\nSummary:")

    print(summary_path)


# =====================================================
# 5. Main
# =====================================================

if __name__ == "__main__":

    run_batch()