"""Kaggle에서 대회 원본 데이터를 내려받는다 (Colab처럼 로컬에 data/가 없을 때만 사용).

필요: pip install kagglehub + Kaggle API 인증 (대회에 참가한 계정)
실행: python src/s01_data/download_data.py
받은 데이터를 그대로 쓰려면: python src/s01_data/convert_labels.py --data <train_images 폴더가 들어 있는 경로>
"""
import kagglehub

path = kagglehub.competition_download('ai-16-object-detection')
print("Path to competition files:", path)
