#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_dir="$repo_dir/data/Medium_Room"
dataset_url="${FAST_RIR_DATA_URL:-https://zenodo.org/records/24352172/files/FAST-RIR-data.zip?download=1}"
dataset_sha256="d1459a5f5dcc7e3f872e9fbb2a9103ba857f546c60c1ab393719c0c855b71c55"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        openssl dgst -sha256 "$1" | awk '{print $NF}'
    fi
}

if [[ -d "$data_dir/RIR" \
      && -f "$data_dir/train/embeddings.pickle" \
      && -f "$data_dir/train/filenames.pickle" ]]; then
    rir_count="$(find "$data_dir/RIR" -maxdepth 1 -type f -name 'RIR-*.wav' | wc -l | tr -d ' ')"
    if [[ "$rir_count" == "75000" ]]; then
        echo "FAST-RIR training data already exists at $data_dir"
        exit 0
    fi
    echo "Expected 75000 RIR files in $data_dir, found $rir_count." >&2
    exit 1
fi

if [[ -e "$data_dir" ]]; then
    echo "Refusing to overwrite incomplete data directory: $data_dir" >&2
    exit 1
fi

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/fast-rir-data.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT
archive_file="$work_dir/FAST-RIR-data.zip"

echo "Downloading the FAST-RIR training data from Zenodo record 24352172..."
curl -L --fail --retry 3 --continue-at - --output "$archive_file" "$dataset_url"

actual_sha256="$(sha256_file "$archive_file")"
if [[ "$actual_sha256" != "$dataset_sha256" ]]; then
    echo "Dataset checksum mismatch: expected $dataset_sha256, got $actual_sha256" >&2
    exit 1
fi

unzip -q "$archive_file" -d "$work_dir/extracted"

extracted_data="$work_dir/extracted/data/Medium_Room"
if [[ ! -d "$extracted_data/RIR" \
      || ! -f "$extracted_data/train/embeddings.pickle" \
      || ! -f "$extracted_data/train/filenames.pickle" ]]; then
    echo "The downloaded archive does not contain the expected FAST-RIR data layout." >&2
    exit 1
fi

rir_count="$(find "$extracted_data/RIR" -maxdepth 1 -type f -name 'RIR-*.wav' | wc -l | tr -d ' ')"
if [[ "$rir_count" != "75000" ]]; then
    echo "Dataset validation failed: expected 75000 RIR files, found $rir_count." >&2
    exit 1
fi

mkdir -p "$repo_dir/data" "$repo_dir/output"
mv "$extracted_data" "$data_dir"
echo "Installed FAST-RIR training data at $data_dir"
