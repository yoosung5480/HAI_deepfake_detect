from GenD.src.retinaface import prepare_model

from src.inference_preprocessor.inferecne_preprocess import run_inference_preprocess
from src.utils.my_paths import (
    RAW_TEST_DIR,
    PREPROCESSED_DIR,
    TEST_CONFIG_PATH,
    SUBMISSION_INFO_PATH,
)

print("RAW_TEST_DIR:", RAW_TEST_DIR)
print("PREPROCESSED_DIR:", PREPROCESSED_DIR)
print("TEST_CONFIG_PATH:", TEST_CONFIG_PATH)

retinaface_detector = prepare_model(det_thres=0.4)
print("RetinaFace loaded")


run_inference_preprocess(
    face_detector=retinaface_detector,
    face_classifier=None,
    num_frames=32,
    top_k=5,
    submission_info_path=SUBMISSION_INFO_PATH,  # 있으면 초기화 대상
)
