#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch


DOMAIN_LAYOUTS = {
    "full": ("power_spectrum", "iq_square_spectrum_magnitude", "iq_cube_spectrum_magnitude"),
}

EXPECTED_OUTPUT_COUNT = len(DOMAIN_LAYOUTS)


def resolve_device(device_arg: str | None = None) -> torch.device:
    if device_arg:
        requested = torch.device(device_arg)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device_arg}' but CUDA is not available.")
        return requested

    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def normalize_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim == 1:
        labels = labels.reshape(-1)
    elif labels.ndim == 2:
        if 1 in labels.shape:
            labels = labels.reshape(-1)
        elif np.allclose(labels.sum(axis=1), 1.0):
            labels = np.argmax(labels, axis=1)
        elif np.allclose(labels.sum(axis=0), 1.0):
            labels = np.argmax(labels, axis=0)
        else:
            raise RuntimeError(f"Unsupported 2D label shape: {labels.shape}")
    else:
        labels = labels.reshape(-1)

    return labels.astype(np.int64, copy=False)


def load_adsb_iq_mat(input_path: Path) -> tuple[np.ndarray, np.ndarray]:
    print(f"Loading signal data from: {input_path}")

    with h5py.File(input_path, "r") as hf:
        keys = list(hf.keys())
        if len(keys) < 2:
            raise RuntimeError(f"{input_path} must contain at least two datasets, found: {keys}")

        first = np.transpose(np.array(hf.get(keys[0]), dtype=np.float32))
        second = np.transpose(np.array(hf.get(keys[1]), dtype=np.float32))

    if first.ndim == 3:
        iq_data = first.swapaxes(1, 2)
        labels = second
    elif second.ndim == 3:
        iq_data = second.swapaxes(1, 2)
        labels = first
    else:
        raise RuntimeError(f"Dimension error. first: {first.shape}, second: {second.shape}")

    if iq_data.ndim != 3 or iq_data.shape[1] != 2:
        raise RuntimeError(f"Expected IQ data with shape [B, 2, N], got {iq_data.shape}")

    labels = normalize_labels(labels.astype(np.float32, copy=False))

    print(f"Signal tensor shape: {iq_data.shape}")
    print(f"Label shape: {labels.shape}")
    return np.ascontiguousarray(iq_data, dtype=np.float32), labels


def compute_feature_domains(iq_data: np.ndarray, device: torch.device) -> dict[str, np.ndarray]:
    iq_tensor = torch.as_tensor(iq_data, dtype=torch.float32, device=device)
    complex_signal = torch.complex(iq_tensor[:, 0, :], iq_tensor[:, 1, :])

    # Power, square, and cube spectra provide complementary RF priors.
    fft_complex = torch.fft.fft(complex_signal, dim=-1)
    fft_shifted = torch.fft.fftshift(fft_complex, dim=-1)
    fft_magnitude_tensor = torch.abs(fft_shifted)

    signal_length = complex_signal.size(-1)
    power_spectrum_tensor = (fft_magnitude_tensor ** 2) / signal_length

    power_cpu = power_spectrum_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    complex_cpu = complex_signal.detach().cpu().numpy()
    rms = np.sqrt(np.mean(np.abs(complex_cpu) ** 2, axis=1, keepdims=True) + 1e-12)
    normalized_complex = complex_cpu / rms

    iq_square = normalized_complex**2
    iq_cube = normalized_complex**3
    iq_square_spectrum = np.fft.fftshift(np.fft.fft(iq_square, axis=-1), axes=-1)
    iq_square_spectrum_magnitude = np.abs(iq_square_spectrum).astype(np.float32, copy=False)
    iq_cube_spectrum = np.fft.fftshift(np.fft.fft(iq_cube, axis=-1), axes=-1)
    iq_cube_spectrum_magnitude = np.abs(iq_cube_spectrum).astype(np.float32, copy=False)

    return {
        "power_spectrum": np.ascontiguousarray(power_cpu),
        "iq_square_spectrum_magnitude": np.ascontiguousarray(iq_square_spectrum_magnitude),
        "iq_cube_spectrum_magnitude": np.ascontiguousarray(iq_cube_spectrum_magnitude),
    }


def l2_normalize_rows(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float32, copy=False), copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.ascontiguousarray(values / np.maximum(norms, eps), dtype=np.float32)


def combine_domains(
    domains: dict[str, np.ndarray],
    layout: tuple[str, ...],
    normalize_each_domain: bool = True,
) -> np.ndarray:
    parts = []
    for name in layout:
        values = domains[name]
        if normalize_each_domain:
            values = l2_normalize_rows(values)
        parts.append(values)

    combined = np.concatenate(parts, axis=-1)
    return np.ascontiguousarray(combined, dtype=np.float32)


def save_processed_h5(
    save_path: Path,
    data: np.ndarray,
    labels: np.ndarray,
    domain_lengths: tuple[int, ...],
    feature_layout: tuple[str, ...],
    source_file: Path,
    normalize_each_domain: bool,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving processed data to: {save_path}")

    with h5py.File(save_path, "w") as hf:
        hf.create_dataset("X_processed", data=data, compression="gzip")
        hf.create_dataset("Y_processed", data=labels.astype(np.int64, copy=False), compression="gzip")
        hf.attrs["source_file"] = str(source_file)
        hf.attrs["signal_length"] = int(domain_lengths[0]) if domain_lengths else int(data.shape[1])
        hf.attrs["feature_layout"] = "|".join(feature_layout)
        hf.attrs["domain_lengths"] = np.asarray(domain_lengths, dtype=np.int32)
        hf.attrs["num_domains"] = len(feature_layout)
        hf.attrs["nonlinear_domains"] = (
            "rms_normalized_iq_square_spectrum_magnitude|"
            "rms_normalized_iq_cube_spectrum_magnitude"
        )
        hf.attrs["domain_normalization"] = (
            "sample_l2_before_concat" if normalize_each_domain else "none"
        )

    print(f"Saved shape: {data.shape}")


def build_output_paths(output_dir: Path, input_path: Path) -> dict[str, Path]:
    base_name = input_path.name
    stem = input_path.stem
    suffix = input_path.suffix

    output_paths = {"full": output_dir / f"know_{base_name}"}
    for variant_name in DOMAIN_LAYOUTS:
        if variant_name == "full":
            continue
        output_paths[variant_name] = output_dir / f"know_{stem}_{variant_name}{suffix}"
    return output_paths


def clean_old_outputs(output_dir: Path, input_path: Path, output_paths: dict[str, Path]) -> None:
    stem = input_path.stem
    suffix = input_path.suffix
    expected_paths = {path.resolve(strict=False) for path in output_paths.values()}
    stale_paths = []

    for candidate in output_dir.glob(f"know_{stem}*{suffix}"):
        resolved = candidate.resolve(strict=False)
        if resolved not in expected_paths:
            stale_paths.append(candidate)

    failed_paths = []
    for path in stale_paths:
        try:
            print(f"Removing stale output: {path}")
            path.unlink()
        except OSError as exc:
            failed_paths.append(path)
            print(f"Warning: could not remove stale output {path}: {exc}")

    if stale_paths:
        removed_count = len(stale_paths) - len(failed_paths)
        print(f"Removed {removed_count} stale output file(s).")
    if failed_paths:
        print("Some stale outputs could not be removed; the current output will still be generated.")


def process_one_file(
    input_path: Path,
    output_dir: Path,
    device: torch.device,
    clean_old: bool,
) -> None:
    iq_data, labels = load_adsb_iq_mat(input_path)
    domains = compute_feature_domains(iq_data=iq_data, device=device)
    output_paths = build_output_paths(output_dir=output_dir, input_path=input_path)

    if len(output_paths) != EXPECTED_OUTPUT_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_OUTPUT_COUNT} output paths, got {len(output_paths)}")
    if clean_old:
        clean_old_outputs(output_dir=output_dir, input_path=input_path, output_paths=output_paths)

    for variant_name, layout in DOMAIN_LAYOUTS.items():
        feature_data = combine_domains(domains=domains, layout=layout, normalize_each_domain=True)
        domain_lengths = tuple(int(domains[name].shape[1]) for name in layout)
        save_processed_h5(
            save_path=output_paths[variant_name],
            data=feature_data,
            labels=labels,
            domain_lengths=domain_lengths,
            feature_layout=layout,
            source_file=input_path,
            normalize_each_domain=True,
        )

    print(f"Finished: {input_path.name}; generated {len(output_paths)} MAT/H5 file(s).")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Process ADS-B IQ MAT files into validated normalized multi-domain features."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=str(script_dir / "Data" / "ADS-B_IQ_4800.mat"),
        help="Input ADS-B IQ MAT/H5 file.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory. Defaults to a 'know' directory beside the input file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device string, e.g. cpu, cuda:0, cuda:1. Defaults to cuda:0 if available.",
    )
    parser.add_argument(
        "--clean_old_outputs",
        action="store_true",
        help="Remove stale know_<input_stem>*.mat outputs that are not one of the current four files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path).expanduser().resolve(strict=False)
    output_dir = (
        Path(args.out_dir).expanduser().resolve(strict=False)
        if args.out_dir
        else input_path.parent / "know"
    )
    device = resolve_device(args.device)

    print(f"Using device for computation: {device}")
    print(f"Input file: {input_path}")
    print(f"Output directory: {output_dir}")

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. "
            "Place the raw ADS-B file at this path or pass --input_path."
        )

    process_one_file(
        input_path=input_path,
        output_dir=output_dir,
        device=device,
        clean_old=args.clean_old_outputs,
    )
    print("\nADS-B multi-domain feature extraction completed.")


if __name__ == "__main__":
    main()
