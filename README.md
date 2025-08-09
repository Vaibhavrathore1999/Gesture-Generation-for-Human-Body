# Kinector: A Text-Conditioned 2D Gesture Generator

**Kinector** is a lightweight, 2D pose-conditioned gesture generation pipeline that uses your own short videos (5-8 clips) to train a model capable of producing stick-figure animations from text descriptions.

It extracts 2D body keypoints using Google's MediaPipe, trains a small Gated Recurrent Unit (GRU) network to predict per-frame pose deltas, and renders stick-figure MP4 videos from your text prompts.

---

## ⚙ How It Works: The Pipeline

The project follows a simple but effective pipeline to go from raw video footage to a generated gesture animation:

- **Raw Videos** → 2D Keypoint Extraction → Text Vectorization (BoW) → GRU Model Training → Generated Animation

### Data Input:
You provide 5-8 short video clips (10-20 seconds each) of a person performing gestures (e.g., explaining, presenting).

### Keypoint Extraction:
MediaPipe's BlazePose model processes each video to extract the (x, y) coordinates of 33 body landmarks for every frame.

### Text Conditioning:
Each video is paired with a short text description (e.g., "Explaining a simple idea calmly"). These texts are converted into numerical vectors using a Bag-of-Words (BoW) approach.

### Model Training:
A GRU model is trained to predict the change (delta) in pose from one frame to the next, conditioned on a starting pose and the text vector.

### Inference:
To generate a new gesture, you provide a starting pose and a new text prompt. The model then autoregressively predicts a sequence of pose deltas to create an animation.

---

##  Features

- **Train on Your Own Data:** Easily train the model on a small dataset of your own videos.
- **Lightweight Model:** Uses a small GRU network that trains quickly on a standard CPU or GPU.
- **Text-to-Gesture:** Generate new gestures by simply writing a descriptive text prompt.
- **Minimal Dependencies:** Built with well-known libraries like PyTorch, OpenCV, and MediaPipe.
- **Easy to Understand:** The entire pipeline is contained within a single, well-commented Jupyter Notebook.

---

##  Getting Started

### 1. Prerequisites

Make sure you have Python 3.8+ installed. You will also need to install the required libraries.

### 2. Installation

First, clone the repository to your local machine:

```bash
git clone https://github.com/YOUR_USERNAME/Kinector.git
cd Kinector
```
Next, install the dependencies. It's recommended to use a virtual environment.
```bash
pip install mediapipe==0.10.14 opencv-python tqdm numpy scipy torch torchvision torchaudio
```
##. Project Setup
The project expects a specific folder structure. The included Jupyter Notebook will create this for you, but here is an overview:
```bash
Kinector/
├── gesture_gen_2d/
│   ├── raw_videos/         <-- Place your .mp4/.mov files here
│   ├── metadata.csv        <-- Create this file to describe your videos
│   ├── keypoints_2d/       <-- Generated keypoints will be saved here
│   └── dataset/            <-- Training data and model outputs go here
└── gesture_gen_2d_pipeline.ipynb
```
## Model Details
The core of the gesture generation is a Gated Recurrent Unit (GRU) network.
Input: At each timestep, the model takes the current pose and the text embedding as input.
Architecture: It consists of a GRU layer followed by a linear layer. The GRU maintains a hidden state to remember the motion sequence, while the linear layer maps the GRU's output to the predicted pose delta.
Output: The model outputs a vector representing the predicted change in (x, y) coordinates for all 33 body keypoints for the next frame.
Loss Function: The model is trained using Mean Squared Error (MSE) loss, which measures the difference between the predicted pose deltas and the actual deltas from the training data.

