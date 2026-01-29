from pathlib import Path
import os 

# TEST_CONFIG_PATH = Path("test_data/config/test_config.txt")
# SUBMISSION_INFO_PATH = Path("test_data/config/submisson_info.txt")
# PREPROCESSED_PATH = Path("test_data/datasets/test/preprocessed_test")     

STEP1_BASE = "/SSD4/home/yoosung/HAI/config/datasets/STEP1"
STEP2_BASE = "/SSD4/home/yoosung/HAI/config/datasets/STEP2"
VAL_BASE = "/SSD4/home/yoosung/HAI/config/datasets/VAL"
FF_YOUTUBE_BASE = "/SSD4/home/yoosung/HAI/config/datasets/FF_youtube"
FF_ACTOR_BASE   = "/SSD4/home/yoosung/HAI/config/datasets/FF_actor"
DIFF_BASE       = "/SSD4/home/yoosung/HAI/config/datasets/DIFF"
BASE_TEST_DIR = "test_data"
TEST_CONFIG_PATH = os.path.join(BASE_TEST_DIR, "config", "test_config.txt")
SUBMISSION_INFO_PATH = os.path.join(BASE_TEST_DIR, "config", "submisson_info.txt")
RAW_TEST_DIR = Path("/SSD4/home/yoosung/HAI/test_data/datasets/raw_data")
PREPROCESSED_DIR = os.path.join(
    BASE_TEST_DIR, "datasets", "preprocessed_test"
)
