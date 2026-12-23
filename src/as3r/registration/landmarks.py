from __future__ import annotations

import html
import json

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from matplotlib import colormaps
from PIL import Image

from as3r.geometry.transform import validate_affine_correspondences

@dataclass(frozen=True)
class LandmarkSet:
    """
    Store corresponding landmarks between two images.

    Coordinates use (x, y) pixel convention.
    """

    moving_points: np.ndarray
    reference_points: np.ndarray

    moving_shape: tuple[int, int]
    reference_shape: tuple[int, int]


def create_landmark_selector(
    moving: np.ndarray,
    reference: np.ndarray,
    output_dir: str | Path,
    *,
    moving_name: str = "AFM",
    reference_name: str = "SEM",
) -> Path:
    """
    Generate an interactive HTML page for manual landmark selection.

    The user selects corresponding points alternately:

        1. Click a point in the moving image.
        2. Click the corresponding point in the reference image.
        3. Repeat.

    The resulting coordinates can be downloaded as JSON.

    Args:
        moving: Moving image, normally AFM.
        reference: Reference image, normally SEM.
        output_dir: Directory for generated preview files.
        moving_name: Display name of the moving image.
        reference_name: Display name of the reference image.

    Returns:
        Path to the generated HTML page.
    """

    moving = _validate_image(moving, "moving")
    reference = _validate_image(reference, "reference")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate image previews.
    moving_preview = output_dir / "moving_preview.png"
    reference_preview = output_dir / "reference_preview.png"

    _save_preview(
        moving,
        moving_preview,
        colormap="viridis",
    )

    _save_preview(
        reference,
        reference_preview,
        colormap=None,
    )

    # 2. Generate interactive HTML.
    html_path = output_dir / "landmark_selector.html"

    html_content = _build_html(
        moving_name=moving_name,
        reference_name=reference_name,
    )

    html_path.write_text(
        html_content,
        encoding="utf-8",
    )

    return html_path.resolve()


def load_landmarks(
    path: str | Path,
    *,
    moving_shape: tuple[int, int] | None = None,
    reference_shape: tuple[int, int] | None = None,
) -> LandmarkSet:
    """
    Load manually selected landmarks from a JSON file.

    Args:
        path: Path to landmarks.json.
        moving_shape: Expected moving image shape.
        reference_shape: Expected reference image shape.

    Returns:
        LandmarkSet containing corresponding points.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Landmark file not found: {path}"
        )

    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot read landmark file: {path}"
        ) from exc

    if data.get("schema_version") != 1:
        raise ValueError(
            "Unsupported landmark file version."
        )

    if data.get("coordinate_convention") != "xy_pixels":
        raise ValueError(
            "Unsupported coordinate convention."
        )

    stored_moving_shape = _validate_shape(
        data.get("moving_image_shape"),
        "moving_image_shape",
    )

    stored_reference_shape = _validate_shape(
        data.get("reference_image_shape"),
        "reference_image_shape",
    )

    # 1. Check image dimensions.
    if moving_shape is not None:
        if tuple(moving_shape) != stored_moving_shape:
            raise ValueError(
                "Moving image shape does not match "
                "the landmark file."
            )

    if reference_shape is not None:
        if tuple(reference_shape) != stored_reference_shape:
            raise ValueError(
                "Reference image shape does not match "
                "the landmark file."
            )

    # 2. Validate corresponding points.

    moving_points, reference_points = validate_affine_correspondences(
        moving_points=data.get("moving_points"),
        reference_points=data.get("reference_points"),
        moving_shape=stored_moving_shape,
        reference_shape=stored_reference_shape,
        min_points=3,
    )

    return LandmarkSet(
        moving_points=moving_points,
        reference_points=reference_points,
        moving_shape=stored_moving_shape,
        reference_shape=stored_reference_shape,
    )


def _validate_image(
    image: np.ndarray,
    name: str,
) -> np.ndarray:
    """Validate an input image."""

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D image."
        )

    if not np.issubdtype(image.dtype, np.number):
        raise TypeError(
            f"{name} must contain numeric values."
        )

    if np.iscomplexobj(image):
        raise TypeError(
            f"{name} must contain real values."
        )

    if not np.isfinite(image).any():
        raise ValueError(
            f"{name} contains no valid pixels."
        )

    return image


def _save_preview(
    image: np.ndarray,
    output_path: Path,
    *,
    colormap: str | None,
) -> None:
    """
    Save a normalized preview image.

    Normalization is applied only to the preview.
    Original scientific data remains unchanged.
    """

    valid = np.isfinite(image)

    values = image[valid]

    low, high = np.percentile(
        values,
        [1, 99],
    )

    normalized = np.zeros(
        image.shape,
        dtype=np.float32,
    )

    if high > low:
        normalized[valid] = np.clip(
            (image[valid] - low) / (high - low),
            0,
            1,
        )

    if colormap is None:

        preview = np.rint(
            normalized * 255
        ).astype(np.uint8)

        preview[~valid] = 0

        Image.fromarray(preview).save(output_path)

    else:

        cmap = colormaps[colormap]

        preview = cmap(
            normalized,
            bytes=True,
        )[:, :, :3]

        preview[~valid] = 0

        Image.fromarray(
            preview,
            mode="RGB",
        ).save(output_path)


def _validate_shape(
    shape: list[int] | tuple[int, ...] | None,
    name: str,
) -> tuple[int, int]:

    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
    ):
        raise ValueError(
            f"{name} must contain height and width."
        )

    if any(
        isinstance(value, bool)
        or not isinstance(value, int)
        for value in shape
    ):
        raise ValueError(
            f"{name} must contain integer dimensions."
        )

    height, width = shape

    if height <= 0 or width <= 0:
        raise ValueError(
            f"{name} dimensions must be positive."
        )

    return height, width


def _build_html(
    *,
    moving_name: str,
    reference_name: str,
) -> str:

    moving_name = html.escape(moving_name)
    reference_name = html.escape(reference_name)

    template = r"""
<!DOCTYPE html>
<html lang="en">

<head>
<meta charset="UTF-8">

<title>AS3R Landmark Selector</title>

<style>

body {
    font-family: Arial, sans-serif;
    margin: 20px;
    background: #f5f5f5;
}

h1 {
    text-align: center;
}

.instructions {
    background: white;
    padding: 15px;
    margin-bottom: 20px;
    border-radius: 8px;
}

.images {
    display: flex;
    gap: 20px;
    justify-content: center;
    flex-wrap: wrap;
}

.image-card {
    background: white;
    padding: 12px;
    border-radius: 8px;
    width: 47%;
    box-sizing: border-box;
}

.image-card h2 {
    text-align: center;
}

.canvas-wrap {
    width: 100%;
    height: 65vh;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: auto;
    background: #222;
}

canvas {
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    cursor: crosshair;
}

.controls {
    text-align: center;
    margin: 20px;
}

button {
    padding: 10px 18px;
    margin: 5px;
    cursor: pointer;
}

#status {
    font-size: 18px;
    font-weight: bold;
    text-align: center;
    margin: 20px;
}

</style>

</head>

<body>

<h1>AS3R Manual Landmark Selection</h1>

<div class="instructions">

<p>
Select corresponding landmarks between the AFM and SEM images.
</p>

<ol>
<li>Click one feature in the AFM image.</li>
<li>Click the same feature in the SEM image.</li>
<li>Repeat for at least three non-collinear points.</li>
</ol>

<p>
Point order must be consistent between the two images.
</p>

<p>
Coordinates use (x, y) pixel convention.
</p>

</div>


<div class="images">

<div class="image-card">

<h2>__MOVING_TITLE__</h2>

<div class="canvas-wrap">
<canvas id="movingCanvas"></canvas>
</div>

</div>


<div class="image-card">

<h2>__REFERENCE_TITLE__</h2>

<div class="canvas-wrap">
<canvas id="referenceCanvas"></canvas>
</div>

</div>

</div>


<div id="status">
Loading images...
</div>


<div class="controls">

<button onclick="undoLast()">
Undo Last Point
</button>

<button onclick="clearPoints()">
Clear All
</button>

<button onclick="exportPoints()">
Download Landmarks JSON
</button>

</div>


<script>

const state = {
    next: "moving"
};

const images = {

    moving: {
        src: "moving_preview.png",
        canvas: document.getElementById("movingCanvas"),
        points: [],
        image: null
    },

    reference: {
        src: "reference_preview.png",
        canvas: document.getElementById("referenceCanvas"),
        points: [],
        image: null
    }

};


function updateStatus() {

    const count = images.moving.points.length;

    if (state.next === "moving") {

        document.getElementById("status").innerText =
            `Completed pairs: ${count}. Click AFM point ${count + 1}.`;

    } else {

        document.getElementById("status").innerText =
            `Completed pairs: ${count}. Now click the corresponding SEM point ${count + 1}.`;

    }

}


function draw(side) {

    const item = images[side];

    if (!item.image) {
        return;
    }

    const canvas = item.canvas;

    const ctx = canvas.getContext("2d");

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.drawImage(
        item.image,
        0,
        0,
        canvas.width,
        canvas.height
    );

    const scale =
        canvas.getBoundingClientRect().width / canvas.width || 1;

    const radius = 7 / scale;

    item.points.forEach((point, index) => {

        ctx.beginPath();

        ctx.arc(
            point[0],
            point[1],
            radius,
            0,
            Math.PI * 2
        );

        ctx.fillStyle = "#ff3333";

        ctx.fill();

        ctx.lineWidth = 2 / scale;

        ctx.strokeStyle = "#ffffff";

        ctx.stroke();

        ctx.font = `${16 / scale}px Arial`;

        ctx.fillStyle = "#ffffff";

        ctx.fillText(
            String(index + 1),
            point[0] + radius * 1.5,
            point[1] - radius
        );

    });

}


function setupImage(side) {

    const item = images[side];

    const img = new Image();

    item.image = img;

    img.onload = function() {

        item.canvas.width = img.naturalWidth;

        item.canvas.height = img.naturalHeight;

        draw(side);

        updateStatus();

    };

    img.onerror = function() {

        document.getElementById("status").innerText =
            "Failed to load preview images.";

    };

    img.src = item.src;

    item.canvas.addEventListener("click", function(event) {

        if (!item.image) {
            return;
        }

        if (state.next !== side) {

            document.getElementById("status").innerText =
                "Please select the corresponding point in the other image.";

            return;
        }

        const rect = item.canvas.getBoundingClientRect();

        const x = Math.max(
            0,
            Math.min(
                item.canvas.width - 1,
                (event.clientX - rect.left)
                * item.canvas.width / rect.width
            )
        );

        const y = Math.max(
            0,
            Math.min(
                item.canvas.height - 1,
                (event.clientY - rect.top)
                * item.canvas.height / rect.height
            )
        );

        item.points.push([x, y]);

        if (side === "moving") {

            state.next = "reference";

        } else {

            state.next = "moving";

        }

        draw(side);

        updateStatus();

    });

}


function undoLast() {

    if (state.next === "reference") {

        images.moving.points.pop();

        state.next = "moving";

    } else {

        if (images.moving.points.length > 0) {

            images.moving.points.pop();

            images.reference.points.pop();

        }

    }

    draw("moving");

    draw("reference");

    updateStatus();

}


function clearPoints() {

    images.moving.points = [];

    images.reference.points = [];

    state.next = "moving";

    draw("moving");

    draw("reference");

    updateStatus();

}


function exportPoints() {

    const movingPoints = images.moving.points;

    const referencePoints = images.reference.points;

    if (
        movingPoints.length < 3 ||
        movingPoints.length !== referencePoints.length
    ) {

        alert(
            "Please select at least three complete corresponding point pairs."
        );

        return;

    }

    const payload = {

        schema_version: 1,

        coordinate_convention: "xy_pixels",

        moving_image_shape: [
            images.moving.canvas.height,
            images.moving.canvas.width
        ],

        reference_image_shape: [
            images.reference.canvas.height,
            images.reference.canvas.width
        ],

        moving_points: movingPoints,

        reference_points: referencePoints

    };

    const blob = new Blob(
        [JSON.stringify(payload, null, 2)],
        { type: "application/json" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "landmarks.json";

    link.click();

    URL.revokeObjectURL(url);

}


setupImage("moving");

setupImage("reference");

</script>

</body>

</html>
"""

    return (
        template
        .replace("__MOVING_TITLE__", moving_name)
        .replace("__REFERENCE_TITLE__", reference_name)
    )


