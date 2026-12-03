#!/usr/bin/env python3
"""
Partición de VisDrone2019-DET por secuencia (sin fuga de información).

El split oficial comparte 24 secuencias entre train y val.
Este script agrupa por ID de secuencia y distribuye secuencias completas.

Uso:
    python src/split.py --seed 42 --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15
    python src/split.py --verify-only  # solo verifica eval/split.json existente
"""

import argparse
import json
import hashlib
from pathlib import Path
from collections import defaultdict


def extract_sequence_id(filename: str) -> str:
    """
    Extrae el ID de secuencia del nombre de archivo VisDrone.
    Formato: <secuencia>_<frame>_<resto>.jpg
    Ejemplo: "uav0000117_00001_v001" -> "uav0000117"
    """
    # VisDrone usa formato: {sequence}_{frame}_{view}.jpg
    # La secuencia es todo antes del primer '_' que contiene 'uav' o similar
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0].startswith('uav'):
        return parts[0]
    # Fallback: primer segmento antes del primer '_'
    return parts[0]


def build_sequence_groups(dataset_root: Path, splits=('train', 'val', 'test-dev')):
    """
    Construye un mapeo secuencia -> [todos los archivos de esa secuencia en TODOS los splits].
    Agrupa TODAS las imágenes de una secuencia independientemente del split oficial.
    """
    seq_to_files = defaultdict(list)

    for split in splits:
        img_dir = dataset_root / f"VisDrone2019-DET-{split}" / "images"
        if not img_dir.exists():
            continue
        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            seq_id = extract_sequence_id(img_path.stem)
            seq_to_files[seq_id].append({
                'image': img_path.name,
                'annotation': img_path.name.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt'),
                'original_split': split
            })

    return seq_to_files


def assign_sequences(seq_to_files, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Asigna secuencias completas a train/val/test manteniendo ratios aproximados por NÚMERO DE IMÁGENES.
    Usa asignación codiciosa balanceada por tamaño de secuencia.
    """
    import random
    random.seed(seed)

    # Ordenar secuencias por número de imágenes (descendente) para mejor estratificación
    sequences = list(seq_to_files.keys())
    sequences.sort(key=lambda s: len(seq_to_files[s]), reverse=True)

    # Asignación round-robin balanceada por tamaño de imágenes objetivo
    train_seqs, val_seqs, test_seqs = set(), set(), set()
    train_count, val_count, test_count = 0, 0, 0
    total_images = sum(len(v) for v in seq_to_files.values())
    target_train = total_images * train_ratio
    target_val = total_images * val_ratio
    target_test = total_images * test_ratio

    # Asignar secuencias grandes primero al split que más necesite
    for seq in sequences:
        seq_images = len(seq_to_files[seq])

        # Calcular cuánto le falta a cada split
        train_need = max(0, target_train - train_count)
        val_need = max(0, target_val - val_count)
        test_need = max(0, target_test - test_count)

        # Asignar al split con mayor necesidad relativa
        needs = {'train': train_need, 'val': val_need, 'test': test_need}
        target = max(needs, key=needs.get)

        if target == 'train':
            train_seqs.add(seq)
            train_count += seq_images
        elif target == 'val':
            val_seqs.add(seq)
            val_count += seq_images
        else:
            test_seqs.add(seq)
            test_count += seq_images

    return train_seqs, val_seqs, test_seqs


def build_file_lists(seq_to_files, train_seqs, val_seqs, test_seqs, dataset_root):
    """
    Construye listas finales de archivos por partición.
    """
    result = {'train': [], 'val': [], 'test': []}

    for seq_id, files in seq_to_files.items():
        target_split = None
        if seq_id in train_seqs:
            target_split = 'train'
        elif seq_id in val_seqs:
            target_split = 'val'
        elif seq_id in test_seqs:
            target_split = 'test'
        else:
            continue

        for f in files:
            result[target_split].append({
                'sequence': seq_id,
                'original_split': f['original_split'],
                'image': f['image'],
                'annotation': f['annotation']
            })

    return result


def verify_no_leakage(split_data):
    """
    Verifica que no hay secuencias compartidas entre particiones.
    """
    train_seqs = set(item['sequence'] for item in split_data['train'])
    val_seqs = set(item['sequence'] for item in split_data['val'])
    test_seqs = set(item['sequence'] for item in split_data['test'])

    train_val = train_seqs & val_seqs
    train_test = train_seqs & test_seqs
    val_test = val_seqs & test_seqs

    return {
        'train_val_overlap': sorted(train_val),
        'train_test_overlap': sorted(train_test),
        'val_test_overlap': sorted(val_test),
        'clean': len(train_val) == 0 and len(train_test) == 0 and len(val_test) == 0
    }


def compute_sha256(filepath: Path) -> str:
    """Calcula SHA256 de un archivo."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description='VisDrone split por secuencia sin fuga')
    parser.add_argument('--data-root', type=Path, default=Path.home() / 'datasets' / 'visdrone',
                        help='Raíz del dataset (default: ~/datasets/visdrone)')
    parser.add_argument('--output', type=Path, default=Path('eval/split.json'),
                        help='Archivo de salida JSON')
    parser.add_argument('--seed', type=int, default=42, help='Semilla para reproducibilidad')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Proporción train')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Proporción val')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Proporción test')
    parser.add_argument('--verify-only', action='store_true', help='Solo verifica split.json existente')
    args = parser.parse_args()

    if args.verify_only:
        if not args.output.exists():
            print(f"ERROR: {args.output} no existe")
            return 1
        with open(args.output) as f:
            data = json.load(f)
        verification = verify_no_leakage(data)
        print("=== VERIFICACIÓN DE FUGA ===")
        print(f"Train-Val overlap: {len(verification['train_val_overlap'])} secuencias")
        print(f"Train-Test overlap: {len(verification['train_test_overlap'])} secuencias")
        print(f"Val-Test overlap: {len(verification['val_test_overlap'])} secuencias")
        print(f"LIMPIO (sin fuga): {verification['clean']}")
        if not verification['clean']:
            print("SECUNCIAS COMPARTIDAS:")
            for k, v in verification.items():
                if k != 'clean' and v:
                    print(f"  {k}: {v}")
            return 1
        print(f"Train: {len(data['train'])} imágenes, {len(set(d['sequence'] for d in data['train']))} secuencias")
        print(f"Val: {len(data['val'])} imágenes, {len(set(d['sequence'] for d in data['val']))} secuencias")
        print(f"Test: {len(data['test'])} imágenes, {len(set(d['sequence'] for d in data['test']))} secuencias")
        return 0

    # Verificar que existe el dataset
    if not args.data_root.exists():
        print(f"ERROR: Dataset root {args.data_root} no existe")
        print("Ejecuta: bash data/fetch_visdrone.sh")
        return 1

    print(f"Escaneando dataset en: {args.data_root}")
    seq_to_files = build_sequence_groups(args.data_root)
    print(f"Secuencias únicas encontradas: {len(seq_to_files)}")

    # Mostrar distribución original
    orig_train = sum(1 for v in seq_to_files.values() if 'train' in v)
    orig_val = sum(1 for v in seq_to_files.values() if 'val' in v)
    orig_test = sum(1 for v in seq_to_files.values() if 'test-dev' in v)
    print(f"Distribución original de secuencias: train={orig_train}, val={orig_val}, test-dev={orig_test}")

    # Verificar fuga en split oficial
    train_seqs_official = set(k for k, v in seq_to_files.items() if 'train' in v)
    val_seqs_official = set(k for k, v in seq_to_files.items() if 'val' in v)
    overlap_official = train_seqs_official & val_seqs_official
    print(f"FUGA OFICIAL (train ∩ val): {len(overlap_official)} secuencias")
    if overlap_official:
        print(f"  Secuencias: {sorted(overlap_official)}")

    # Asignar secuencias
    train_seqs, val_seqs, test_seqs = assign_sequences(
        seq_to_files, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )
    print(f"Nueva asignación: train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)} secuencias")

    # Construir listas de archivos
    split_data = build_file_lists(seq_to_files, train_seqs, val_seqs, test_seqs, args.data_root)

    # Verificar
    verification = verify_no_leakage(split_data)
    print(f"Verificación sin fuga: {verification['clean']}")
    if not verification['clean']:
        print("ERROR: Fuga detectada en nuevo split")
        return 1

    # Agregar metadatos
    output_data = {
        'metadata': {
            'seed': args.seed,
            'train_ratio': args.train_ratio,
            'val_ratio': args.val_ratio,
            'test_ratio': args.test_ratio,
            'total_sequences': len(seq_to_files),
            'train_sequences': len(train_seqs),
            'val_sequences': len(val_seqs),
            'test_sequences': len(test_seqs),
            'train_images': len(split_data['train']),
            'val_images': len(split_data['val']),
            'test_images': len(split_data['test']),
            'official_leakage_sequences': len(overlap_official),
            'official_leakage_list': sorted(overlap_official)
        },
        'train': split_data['train'],
        'val': split_data['val'],
        'test': split_data['test']
    }

    # Guardar
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"Split guardado en: {args.output}")
    print(f"Train: {len(split_data['train'])} imágenes ({len(train_seqs)} secuencias)")
    print(f"Val: {len(split_data['val'])} imágenes ({len(val_seqs)} secuencias)")
    print(f"Test: {len(split_data['test'])} imágenes ({len(test_seqs)} secuencias)")

    return 0


if __name__ == '__main__':
    exit(main())