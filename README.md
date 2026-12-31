<img width="1440" height="776" alt="Screenshot 2026-12-31 at 6 41 01 PM" src="https://github.com/user-attachments/assets/ce6eadae-63ac-4fce-8dd5-a16a30c737d6" />
<img width="1440" height="776" alt="Screenshot 2026-12-31 at 6 40 12 PM" src="https://github.com/user-attachments/assets/5bf4aa4a-feff-4c09-8049-5ae5602ade36" />
<img width="1440" height="776" alt="Screenshot 2026-12-31 at 6 39 43 PM" src="https://github.com/user-attachments/assets/22dfd0e2-3f6d-4625-a32a-8681092eb34b" />

<img width="2880" height="1800" alt="image" src="https://github.com/user-attachments/assets/c0429300-1331-4a13-9ca5-61ce619d4125" />


# Image Search & Detection

A simple web app that lets you search for photos using a plain English phrase and automatically highlights the exact part of the image that matches what you typed.

**Live Demo:** [http://13.200.242.109](http://13.200.242.109)

## What It Can Do

- **Search Online & Detect:** Type a phrase like `red sports car` or `blue denim shirt`, and the app finds matching photos from the web, then draws a mask and bounding box around the matching area.
- **Single Image Segment:** Upload your own photo, type what you want to find, and adjust the threshold slider to highlight that region.
- **Search Gallery & Detect:** Upload a small set of images to a local gallery, index them, and search across them by text phrase.

## How It Works

The app runs a FastAPI backend with PyTorch and Hugging Face's pretrained `CIDAS/clipseg-rd64-refined` model. It compares your text phrase against image patches on the CPU, highlights the matching areas in teal, and draws orange bounding boxes around detected regions.

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Python
- **AI / Vision:** PyTorch (CPU), Hugging Face Transformers (`CLIPSeg`), Pillow, NumPy
- **Frontend:** Vanilla HTML, CSS (responsive for mobile & desktop), and JavaScript Canvas
- **Deployment:** AWS EC2 (Ubuntu), Nginx, systemd

## Project Structure

```text
Image-Search-Detection/
├── app.py              # FastAPI server and inference endpoints
├── static/
│   └── index.html      # Responsive frontend UI
├── dataset.py          # Dataset helper code
├── model.py            # Model architecture helper code
├── train.py            # Training script
├── requirements.txt    # Python dependencies
└── .gitignore


## Run Locally
1. Clone the repository:
* git clone [https://github.com/rajesh-kumar-patro/Image-Search-Detection.git](https://github.com/rajesh-kumar-patro/Image-Search-Detection.git)
* cd Image-Search-Detection

2. Create and activate a virtual environment:
* python3 -m venv venv
* source venv/bin/activate

3. Install dependencies:
* pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
* pip install -r requirements.txt

4. Start the app:
* uvicorn app:app --host 127.0.0.1 --port 8000

5. Open http://127.0.0.1:8000 in your browser.
