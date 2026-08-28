#!/usr/bin/env python3
"""
Lunar Registration System - Synthetic Data Generator

Generates synthetic lunar-like image pairs with known transformations
for testing and demonstration purposes.
"""
import os
import sys
import json
import numpy as np
import cv2
from pathlib import Path


def generate_lunar_texture(size: tuple = (512, 512),
                           seed: int = None) -> np.ndarray:
    """Generate a synthetic lunar-like texture.

    Creates a grayscale image with features resembling lunar terrain:
    - Crater-like structures
    - Random intensity variations
    - Smooth terrain gradients
    """
    if seed is not None:
        np.random.seed(seed)

    h, w = size
    img = np.zeros((h, w), dtype=np.float64)

    # Base terrain with Perlin-like noise (multi-scale)
    for scale in [1, 2, 4, 8, 16]:
        noise = np.random.randn(h // scale + 1, w // scale + 1)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        img += noise * (0.5 ** np.log2(scale))

    # Normalize to [0, 255]
    img = (img - img.min()) / (img.max() - img.min() + 1e-10) * 255

    # Add crater-like circular features
    n_craters = np.random.randint(5, 20)
    for _ in range(n_craters):
        cx = np.random.randint(50, w - 50)
        cy = np.random.randint(50, h - 50)
        radius = np.random.randint(10, 40)

        # Create crater depression
        for y in range(max(0, cy - radius * 2), min(h, cy + radius * 2)):
            for x in range(max(0, cx - radius * 2), min(w, cx + radius * 2)):
                dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                if dist < radius:
                    # Inner depression
                    factor = 1.0 - 0.3 * (1.0 - dist / radius)
                    img[y, x] *= factor
                elif dist < radius * 1.2:
                    # Raised rim
                    factor = 1.0 + 0.1 * (1.0 - (dist - radius) / (radius * 0.2))
                    img[y, x] *= factor

    # Add some texture noise
    texture_noise = np.random.randn(h, w) * 3
    img += texture_noise

    # Clip and convert
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Apply slight Gaussian smoothing
    img = cv2.GaussianBlur(img, (3, 3), 0.5)

    return img


def apply_transformation(image: np.ndarray,
                         scale: float = 1.0,
                         rotation: float = 0.0,
                         translation: tuple = (0, 0),
                         brightness: float = 1.0,
                         noise_level: float = 0.0,
                         perspective: float = 0.0) -> tuple:
    """Apply a known transformation to an image.

    Returns:
        Tuple of (transformed_image, transformation_params)
    """
    h, w = image.shape[:2]
    center = (w / 2, h / 2)

    # Build transformation matrix
    M = cv2.getRotationMatrix2D(center, rotation, scale)

    # Add translation
    M[0, 2] += translation[0]
    M[1, 2] += translation[1]

    # Apply affine transformation
    transformed = cv2.warpAffine(image, M, (w, h),
                                  borderMode=cv2.BORDER_REFLECT)

    # Apply perspective distortion if requested
    if perspective > 0:
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        offset = perspective * min(w, h) * 0.01
        pts2 = np.float32([
            [offset, offset],
            [w - offset, offset * 0.5],
            [offset * 0.5, h - offset],
            [w - offset * 0.5, h - offset * 0.5]
        ])
        H = cv2.getPerspectiveTransform(pts1, pts2)
        transformed = cv2.warpPerspective(transformed, H, (w, h))

    # Brightness adjustment
    if brightness != 1.0:
        transformed = np.clip(transformed.astype(np.float64) * brightness, 0, 255).astype(np.uint8)

    # Add noise
    if noise_level > 0:
        noise = np.random.randn(*transformed.shape) * noise_level * 255
        transformed = np.clip(transformed.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    params = {
        "scale": scale,
        "rotation_degrees": rotation,
        "translation_x": translation[0],
        "translation_y": translation[1],
        "brightness": brightness,
        "noise_level": noise_level,
        "perspective": perspective,
        "affine_matrix": M.tolist()
    }

    return transformed, params


def generate_dataset(output_dir: str = "data/samples",
                     num_pairs: int = 5):
    """Generate a synthetic dataset of lunar image pairs with ground truth."""
    os.makedirs(output_dir, exist_ok=True)

    dataset = {
        "pairs": [],
        "description": "Synthetic lunar image pairs with known transformations"
    }

    transform_configs = [
        {"scale": 0.5, "rotation": 0, "translation": (50, 30),
         "brightness": 1.0, "noise_level": 0, "perspective": 0},
        {"scale": 1.0, "rotation": 15, "translation": (-30, 20),
         "brightness": 1.2, "noise_level": 0.02, "perspective": 0},
        {"scale": 0.8, "rotation": -25, "translation": (100, -50),
         "brightness": 0.7, "noise_level": 0.01, "perspective": 2},
        {"scale": 1.5, "rotation": 45, "translation": (0, 0),
         "brightness": 1.5, "noise_level": 0.03, "perspective": 0},
        {"scale": 0.25, "rotation": 0, "translation": (0, 0),
         "brightness": 0.8, "noise_level": 0.02, "perspective": 5},
    ]

    for i in range(min(num_pairs, len(transform_configs))):
        config = transform_configs[i]
        seed = 42 + i

        # Generate reference image
        reference = generate_lunar_texture((512, 512), seed=seed)

        # Apply transformation to create source
        source, gt_params = apply_transformation(
            reference,
            scale=config["scale"],
            rotation=config["rotation"],
            translation=config["translation"],
            brightness=config["brightness"],
            noise_level=config["noise_level"],
            perspective=config["perspective"]
        )

        # Save images
        ref_path = os.path.join(output_dir, f"pair_{i:02d}_reference.png")
        src_path = os.path.join(output_dir, f"pair_{i:02d}_source.png")

        cv2.imwrite(ref_path, reference)
        cv2.imwrite(src_path, source)

        # Generate ground truth correspondences
        gt_correspondences = []
        h, w = reference.shape[:2]
        grid_size = 50
        for gy in range(grid_size, h - grid_size, grid_size):
            for gx in range(grid_size, w - grid_size, grid_size):
                gt_correspondences.append({
                    "source_x": float(gx),
                    "source_y": float(gy),
                    "reference_x": float(gx),
                    "reference_y": float(gy)
                })

        pair_info = {
            "pair_id": i,
            "source": src_path,
            "reference": ref_path,
            "ground_truth": gt_params,
            "num_ground_truth_points": len(gt_correspondences),
            "description": f"Pair {i}: scale={config['scale']}, "
                          f"rotation={config['rotation']}°, "
                          f"translation=({config['translation'][0]},{config['translation'][1]})"
        }

        dataset["pairs"].append(pair_info)

    # Save dataset metadata
    meta_path = os.path.join(output_dir, "dataset.json")
    with open(meta_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Generated {len(dataset['pairs'])} synthetic pairs in {output_dir}")
    for pair in dataset["pairs"]:
        print(f"  {pair['description']}")

    return dataset


if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "data/samples"
    generate_dataset(output_dir)
