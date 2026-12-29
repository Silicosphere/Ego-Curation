#!/usr/bin/env bash
#
# Score a small sample of videos from any benchmark packed as a tar archive
# (.tar.gz / .tgz / .tar) with the V-JEPA surprise pipeline.
# Submit from the repository root:
#
#   sbatch scripts/score/score_benchmark.sh                       # intphys_v1 dev, 10 videos
#   BENCH=intphys_v1 SPLIT=dev N_VIDEOS=20 sbatch --job-name=bench-score scripts/score/score_benchmark.sh
#   TARBALL=/path/to/other.tar.gz BENCH=mybench SPLIT=test sbatch scripts/score/score_benchmark.sh
#
# Settings (environment variables, all optional):   
#   BENCH            benchmark folder / label        (default: intphys_v1)
#   SPLIT            split name, used for the file   (default: dev)
#   TARBALL          archive path   (default: $DATA_ROOT/benchmarks_data/$BENCH/$SPLIT.tar.gz)
#   N_VIDEOS         how many videos to score        (default: 10)
#   MODEL_SIZE, SAMPLE_FPS, CONTEXT_FRAMES, TARGET_FRAMES, STRIDE_DURATION   pipeline settings
#   EXTRACT_CLIPS    1 = cut each scored segment into a clip after scoring (default), 0 = skip
#   FRAMES_FPS       fps used only when the archive holds image-frame folders (default: 15)
#
# Output, named after benchmark / split / sample size / model:
#
#   runs_results/<BENCH>_<SPLIT>_n<N>_<model>_<jobid>/
#       results.csv  segments/  clips/  videos/  selected_videos.txt  labels/
#
# Resources come from the Ego4D profiling in score_all_folds.sh (15.6 GiB peak RSS,
# ~1 effective core).
#
#SBATCH --job-name=bench-score
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=bench-score-%j.out
#SBATCH --error=bench-score-%j.err

set -euo pipefail

# ── settings (override via environment) ──────────────────────────────────────
BENCH="${BENCH:-intphys_v1}"
SPLIT="${SPLIT:-dev}"
N_VIDEOS="${N_VIDEOS:-10}"
MODEL_SIZE="${MODEL_SIZE:-giant}"
SAMPLE_FPS="${SAMPLE_FPS:-4}"
CONTEXT_FRAMES="${CONTEXT_FRAMES:-16}"
TARGET_FRAMES="${TARGET_FRAMES:-8}"
STRIDE_DURATION="${STRIDE_DURATION:-6.0}"
# Only used if the tarball holds PNG frame folders instead of ready-made videos.
FRAMES_FPS="${FRAMES_FPS:-15}"
# Cut every scored segment out of its video after scoring (0 to skip).
EXTRACT_CLIPS="${EXTRACT_CLIPS:-1}"

source scripts/env.sh

TARBALL="${TARBALL:-$DATA_ROOT/benchmarks_data/$BENCH/$SPLIT.tar.gz}"
OUT_DIR="runs_results/${BENCH}_${SPLIT}_n${N_VIDEOS}_${MODEL_SIZE}_${SLURM_JOB_ID:-local}"

# Extract into node-local scratch: it is fast and does not count against the /data
# file quota (some benchmarks ship thousands of PNG frames per clip). Deleted on exit.
WORK="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/bench.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$OUT_DIR/labels"
echo "=== job ${SLURM_JOB_ID:-local} on $(hostname) | started $(date -Iseconds) ==="
echo "=== GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ==="
echo "=== tarball: $TARBALL"
echo "=== output:  $OUT_DIR"

[[ -f "$TARBALL" ]] || { echo "ERROR: $TARBALL not found" >&2; exit 1; }

# ── 1. list the archive once and pick the first N videos ─────────────────────
tar -tf "$TARBALL" > "$WORK/members.txt"
echo "=== archive has $(wc -l < "$WORK/members.txt") entries; top-level layout:"
sed -n "1,15p" "$WORK/members.txt"

if grep -qiE '\.(mp4|avi|mkv|webm)$' "$WORK/members.txt"; then
    MODE=video
    grep -iE '\.(mp4|avi|mkv|webm)$' "$WORK/members.txt" | sort | sed -n "1,${N_VIDEOS}p" > "$WORK/picked.txt"
else
    MODE=frames
    # Candidate frames: all images. If the archive has "scene/" folders (IntPhys: scene,
    # depth, masks...), keep only those so depth/mask maps are never scored as clips.
    grep -iE '\.(png|jpe?g)$' "$WORK/members.txt" > "$WORK/images.txt" || true
    if grep -q '/scene/' "$WORK/images.txt"; then
        grep '/scene/' "$WORK/images.txt" > "$WORK/images_scene.txt"
        mv "$WORK/images_scene.txt" "$WORK/images.txt"
    fi
    # A "video" is the folder of frames (the parent of scene/ when frames sit in scene/).
    sed -E 's#/[^/]+$##; s#/scene$##' "$WORK/images.txt" | sort -u | sed -n "1,${N_VIDEOS}p" > "$WORK/picked.txt"
fi
echo "=== mode: $MODE | picked $(wc -l < "$WORK/picked.txt") of requested $N_VIDEOS"
[[ -s "$WORK/picked.txt" ]] || { echo "ERROR: no videos or frame folders found in archive" >&2; exit 1; }

# ── 2. extract only the picked videos (plus their status.json labels) ────────
if [[ "$MODE" == video ]]; then
    tar -xf "$TARBALL" -C "$WORK" -T "$WORK/picked.txt"
    mapfile -t VIDEOS < <(sed "s#^#$WORK/#" "$WORK/picked.txt")
    # Copy a sibling status.json (possible/impossible label) if the archive has one.
    while IFS= read -r v; do
        s="$(dirname "$v")/status.json"
        [[ -f "$s" ]] && cp "$s" "$OUT_DIR/labels/$(basename "$(dirname "$v")")_$(basename "$v").status.json" || true
    done < <(printf '%s\n' "${VIDEOS[@]}")
    # Keep the videos with the results: the segment CSVs point at these paths, so the
    # clips can be cut after scoring (node-local scratch is deleted when the job ends).
    mkdir -p "$OUT_DIR/videos"; KEPT=()
    for v in "${VIDEOS[@]}"; do
        d="$OUT_DIR/videos/$(echo "${v#"$WORK"/}" | tr '/' '_')"; cp "$v" "$d"; KEPT+=("$d")
    done
    VIDEOS=("${KEPT[@]}")
else
    # Keep only the chosen clips' frames (plus status.json labels).
    { cat "$WORK/images.txt"; grep -E '/status\.json$' "$WORK/members.txt" || true; } \
        | grep -F -f <(sed 's#$#/#' "$WORK/picked.txt") > "$WORK/extract.txt"
    echo "=== extracting $(wc -l < "$WORK/extract.txt") files"
    tar -xf "$TARBALL" -C "$WORK" -T "$WORK/extract.txt"

    mkdir -p "$OUT_DIR/videos"
    VIDEOS=()
    while IFS= read -r dir; do
        # e.g. dev/O1/12/3  ->  dev_O1_12_3
        name="$(echo "$dir" | sed -E 's#^\./##; s#/#_#g')"
        out="$OUT_DIR/videos/$name.mp4"
        fdir="$WORK/$dir"; [[ -d "$fdir/scene" ]] && fdir="$fdir/scene"
        # Symlink the sorted frames as 000001.<ext>, 000002.<ext>, ... and encode that
        # image sequence (exact frame count, no glob support or timestamp rounding needed).
        shopt -s nullglob nocaseglob
        frames=("$fdir"/*.png "$fdir"/*.jpg "$fdir"/*.jpeg)
        shopt -u nullglob nocaseglob
        if [[ ${#frames[@]} -eq 0 ]]; then
            echo "ERROR: no frames extracted for $dir (looked in $fdir):" >&2
            ls -la "$WORK/$dir" >&2 || true
            exit 1
        fi
        ext="${frames[0]##*.}"
        seqdir="$WORK/seq/$name"; mkdir -p "$seqdir"
        n=0
        for fr in "${frames[@]}"; do
            n=$((n + 1)); ln -s "$fr" "$(printf '%s/%06d.%s' "$seqdir" "$n" "$ext")"
        done
        echo "=== $name: $n frames @ ${FRAMES_FPS} fps"
        ffmpeg -loglevel error -y -framerate "$FRAMES_FPS" -i "$seqdir/%06d.$ext" \
            -c:v libx264 -pix_fmt yuv420p "$out"
        VIDEOS+=("$out")
        [[ -f "$WORK/$dir/status.json" ]] && cp "$WORK/$dir/status.json" "$OUT_DIR/labels/$name.status.json"
    done < "$WORK/picked.txt"
fi

printf '%s\n' "${VIDEOS[@]}" > "$OUT_DIR/selected_videos.txt"
echo "=== scoring ${#VIDEOS[@]} videos:"
printf '    %s\n' "${VIDEOS[@]}"

# ── 3. score ─────────────────────────────────────────────────────────────────
python3 main.py \
  "${VIDEOS[@]}" \
  --model-size "$MODEL_SIZE" \
  --sample-fps "$SAMPLE_FPS" \
  --context-frames "$CONTEXT_FRAMES" \
  --target-frames "$TARGET_FRAMES" \
  --stride-duration "$STRIDE_DURATION" \
  --segments-dir "$OUT_DIR/segments" \
  --output "$OUT_DIR/results.csv"

# ── 4. cut the scored segments out of the videos ─────────────────────────────
# One sub-folder of clips per video (named after it), re-encoded for frame-accurate cuts
# on the CPU: these clips are short, so no NVENC setup is needed.
if [[ "$EXTRACT_CLIPS" == 1 ]]; then
    python3 -m ego_curation.extract "$OUT_DIR"/segments/*.csv \
      --output "$OUT_DIR/clips" \
      --cut-mode reencode \
      --video-codec libx264 \
      --no-audio \
      --jobs 4 \
      --skip-existing
fi

echo "=== done: $(date -Iseconds) | results in $OUT_DIR ==="
