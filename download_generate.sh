#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_dir="$repo_dir/generate"
model_file="$model_dir/netG_epoch_242.pth"
model_sha256="9bf1abd61689fd4b12ea7aa19fb524bac23285069a9b5cd9c4eb8527c0b8d7b5"
checkpoint_url="${FAST_RIR_CHECKPOINT_URL:-https://zenodo.org/records/24352172/files/FAST-RIR-checkpoint.zip?download=1}"
checkpoint_archive_sha256="b5e717f3a4f5e6893eb8b0a216866d56a4006f6de65dbf8d577b0a3e04642f39"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        openssl dgst -sha256 "$1" | awk '{print $NF}'
    fi
}

if [[ -f "$model_file" ]]; then
    actual_sha256="$(sha256_file "$model_file")"
    if [[ "$actual_sha256" == "$model_sha256" ]]; then
        echo "FAST-RIR generator checkpoint already exists at $model_file"
        exit 0
    fi
    echo "Refusing to overwrite checkpoint with unexpected checksum: $model_file" >&2
    exit 1
fi

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/fast-rir-model.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT
archive_file="$work_dir/FAST-RIR-checkpoint.zip"

echo "Downloading the FAST-RIR checkpoint from Zenodo record 24352172..."
curl -L --fail --retry 3 --continue-at - --output "$archive_file" "$checkpoint_url"

actual_sha256="$(sha256_file "$archive_file")"
if [[ "$actual_sha256" != "$checkpoint_archive_sha256" ]]; then
    echo "Checkpoint archive checksum mismatch: expected $checkpoint_archive_sha256, got $actual_sha256" >&2
    exit 1
fi

unzip -q "$archive_file" -d "$work_dir/extracted"
restored_file="$work_dir/extracted/generate/netG_epoch_242.pth"
if [[ ! -f "$restored_file" ]]; then
    echo "The downloaded archive does not contain generate/netG_epoch_242.pth." >&2
    exit 1
fi

actual_sha256="$(sha256_file "$restored_file")"
if [[ "$actual_sha256" != "$model_sha256" ]]; then
    echo "Checkpoint checksum mismatch: expected $model_sha256, got $actual_sha256" >&2
    exit 1
fi

mkdir -p "$model_dir"
mv "$restored_file" "$model_file"
echo "Installed FAST-RIR generator checkpoint at $model_file"
