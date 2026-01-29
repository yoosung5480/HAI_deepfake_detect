#!/bin/bash
set -e

# ===== 공통 설정 =====
BASE_DATASET_DIR="/SSD4/home/yoosung/HAI/datasets"
BASE_CONFIG_DIR="/SSD4/home/yoosung/HAI/config/datasets"
CREATE_SCRIPT="./create_config.sh"
PYTHON_SCRIPT="python downsample_ff_youtube.py"

# ===== 유효성 체크 =====
if [ ! -f "$CREATE_SCRIPT" ]; then
    echo "Error: create_config.sh not found"
    exit 1
fi

chmod +x "$CREATE_SCRIPT"

# =========================
# FF_youtube
# =========================
for SPLIT in train val test; do
    for TYPE in DF F2F FaceSwap FaceShifter NT real real_celebdf; do

        if [ "$TYPE" = "real_celebdf" ]; then
            SRC_DIR="$BASE_DATASET_DIR/Celeb-DF-v2"
            OUT_TXT="$BASE_CONFIG_DIR/FF_youtube/$SPLIT/real_celebdf.txt"
        else
            SRC_DIR="$BASE_DATASET_DIR/FF_youtube/$TYPE"
            OUT_TXT="$BASE_CONFIG_DIR/FF_youtube/$SPLIT/$TYPE.txt"
        fi

        if [ -d "$SRC_DIR" ]; then
            echo "[FF_youtube][$SPLIT][$TYPE]"
            "$CREATE_SCRIPT" "$SRC_DIR" "$OUT_TXT"
        else
            echo "Skip (not found): $SRC_DIR"
        fi
    done
done

# ========================= 
# FF_actor
# =========================
for SPLIT in train val test; do
    for TYPE in DFD real; do
        SRC_DIR="$BASE_DATASET_DIR/FF_actor/$TYPE"
        OUT_TXT="$BASE_CONFIG_DIR/FF_actor/$SPLIT/$TYPE.txt"

        if [ -d "$SRC_DIR" ]; then
            echo "[FF_actor][$SPLIT][$TYPE]"
            "$CREATE_SCRIPT" "$SRC_DIR" "$OUT_TXT"
        else
            echo "Skip (not found): $SRC_DIR"
        fi
    done
done

# =========================
# DIFF (inpaint only)
# =========================
for SPLIT in train val test; do
    for TYPE in inpaint real; do
        SRC_DIR="$BASE_DATASET_DIR/DIFF/$TYPE"
        OUT_TXT="$BASE_CONFIG_DIR/DIFF/$SPLIT/$TYPE.txt"

        if [ -d "$SRC_DIR" ]; then
            echo "[DIFF][$SPLIT][$TYPE]"
            "$CREATE_SCRIPT" "$SRC_DIR" "$OUT_TXT"
        else
            echo "Skip (not found): $SRC_DIR"
        fi
    done
done

echo "✅ All config files generated successfully."

"$PYTHON_SCRIPT"