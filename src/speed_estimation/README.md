# speed estimation



#Setup

- setup python environment and activate it \[optional\]

    ```bash
    python -m venv venv
    venv\Scripts\Activate.ps1
    ```

- install required dependencies

    ```bash
    pip install -r requirements.txt
    ```

- download `vehicles.mp4` file

    ```bash
    python3.10 video_downloader.py
    ```

## 🛠️ script arguments

## ⚙️ run





- ultralytics

    ```bash
    python Checkspeed.py --source_video_path data/vehicles.mp4 --target_video_path data/vehicles-result.mp4 --confidence_threshold 0.3 --iou_threshold 0.5

    ```

## © license


