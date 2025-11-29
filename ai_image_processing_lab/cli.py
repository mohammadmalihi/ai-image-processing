import json
from pathlib import Path
from typing import Optional

import click
import numpy as np

from . import (
    canny_edges,
    gaussian_blur,
    hist_equalization,
    load_image,
    median_blur,
    resize_image,
    rotate_image,
    save_image,
    sharpen,
    sobel_edges,
    to_grayscale,
)
from .core import clip_image


ALGORITHMS = {
    "grayscale": to_grayscale,
    "gaussian_blur": gaussian_blur,
    "median_blur": median_blur,
    "sharpen": sharpen,
    "hist_equalization": hist_equalization,
    "canny_edges": canny_edges,
    "sobel_edges": sobel_edges,
    "rotate": rotate_image,
    "resize": resize_image,
}


def _apply_algorithm(
    name: str,
    image: np.ndarray,
    *,
    params: Optional[dict] = None,
) -> np.ndarray:
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {name}")
    func = ALGORITHMS[name]
    params = params or {}
    result = func(image, **params)
    return clip_image(result)


@click.command()
@click.option("--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "output_path", required=False, type=click.Path(dir_okay=False))
@click.option(
    "--algorithm",
    "algorithm_name",
    required=True,
    type=click.Choice(sorted(ALGORITHMS.keys())),
)
@click.option(
    "--params",
    "params_json",
    required=False,
    type=str,
    help="JSON string of parameters for the algorithm",
)
def main(
    input_path: str,
    output_path: Optional[str],
    algorithm_name: str,
    params_json: Optional[str],
) -> None:
    image = load_image(input_path)

    params: Optional[dict] = None
    if params_json:
        params = json.loads(params_json)

    result = _apply_algorithm(algorithm_name, image, params=params)

    if not output_path:
        src = Path(input_path)
        suffix = f"_{algorithm_name}"
        output_path = str(src.with_name(src.stem + suffix + src.suffix))

    save_image(output_path, result)
    click.echo(output_path)


if __name__ == "__main__":
    main()




