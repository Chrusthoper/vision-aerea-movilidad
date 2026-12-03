#!/usr/bin/env python3
"""
Prepare OOD test dataset from VisDrone test-dev images.
Uses actual test-dev images (different sequences from train/val).
"""
import json
import random
import os
import shutil
from pathlib import Path


def main():
    # Get actual test-dev images
    src_img_dir = Path('/home/christoper/datasets/visdrone/VisDrone2019-DET-test-dev/images')
    src_ann_dir = Path('/home/christoper/datasets/visdrone/VisDrone2019-DET-test-dev/annotations')
    
    all_images = sorted([f.name for f in src_img_dir.glob('*.jpg')])
    print(f'Total test-dev images: {len(all_images)}')
    
    # Extract unique sequences
    sequences = set()
    for img in all_images:
        seq = img.split('_')[0]
        sequences.add(seq)
    print(f'Unique sequences in test-dev: {len(sequences)}')
    print(f'Sample sequences: {sorted(list(sequences))[:10]}')

    # Select 50 random images for OOD test
    random.seed(42)
    ood_images = random.sample(all_images, min(50, len(all_images)))

    # Create OOD test directory
    ood_dir = Path('/home/christoper/vision-aerea-movilidad/eval/ood_test')
    # Clean previous
    if ood_dir.exists():
        shutil.rmtree(ood_dir)
    ood_dir.mkdir(parents=True, exist_ok=True)

    # Copy images and annotations
    copied = 0
    for img in ood_images:
        src = src_img_dir / img
        dst = ood_dir / img
        if src.exists():
            shutil.copy2(src, dst)
            copied += 1

        # Copy annotation
        ann = img.replace('.jpg', '.txt')
        src_ann = src_ann_dir / ann
        dst_ann = ood_dir / ann
        if src_ann.exists():
            shutil.copy2(src_ann, dst_ann)

    print(f'Copied {copied} images to {ood_dir}')
    print('Sample:', ood_images[:5])

    # Write manifest
    manifest = {
        'source': 'VisDrone2019-DET-test-dev (full)',
        'selection': 'random seed=42',
        'num_images': copied,
        'unique_sequences': len(sequences),
        'images': ood_images
    }
    with open(ood_dir / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)


if __name__ == '__main__':
    main()
