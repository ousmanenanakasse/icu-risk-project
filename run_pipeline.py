import glob
import os
import shutil
import subprocess
import urllib.request

S3_BASE_URL = 'https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/training_setA'
SAVE_DIR = 'data/training_setA'


def prepare_data(num_patients=2000):
  os.makedirs(SAVE_DIR, exist_ok=True)
  existing = sorted(glob.glob(f'{SAVE_DIR}/*.psv'))

  if len(existing) < num_patients:
    print(
        f'[1/3] Downloading {num_patients} ICU patient files from PhysioNet'
        ' S3...'
    )
    downloaded = 0
    for i in range(1, num_patients + 200):
      if downloaded >= num_patients:
        break
      fname = f'p{i:06d}.psv'
      dest = os.path.join(SAVE_DIR, fname)
      if os.path.exists(dest):
        downloaded += 1
        continue
      try:
        urllib.request.urlretrieve(f'{S3_BASE_URL}/{fname}', dest)
        downloaded += 1
        if downloaded % 250 == 0:
          print(f'      Downloaded {downloaded}/{num_patients} files...')
      except Exception:
        pass
  else:
    print(f'[1/3] Dataset already present locally ({len(existing)} files).')

  os.makedirs('data/sample_patients', exist_ok=True)
  sample_files = sorted(glob.glob(f'{SAVE_DIR}/*.psv'))[:5]
  for fpath in sample_files:
    shutil.copy(
        fpath, os.path.join('data/sample_patients', os.path.basename(fpath))
    )


if __name__ == '__main__':
  prepare_data(num_patients=2000)
  print('\n[2/3] Building tabular cohort...')
  subprocess.run(['python', 'src/build_dataset.py'], check=True)
  print('\n[3/3] Training models and generating SHAP plots...')
  subprocess.run(['python', 'src/train.py'], check=True)
  print('\nAll done! Run `streamlit run app.py` to open the dashboard.')