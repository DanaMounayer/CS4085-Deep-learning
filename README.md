# CS4085 · Deep Learning

Coursework for **CS4085 Deep Learning** at **Effat University**, College of Engineering (Fall 2026, instructor Dr. Naila Marir).

The labs start with neural networks written from scratch in NumPy (forward and backward propagation, initialization, regularization) and move on to TensorFlow/Keras for CNNs, object detection, image segmentation and recurrent networks. The course project, LABEEB, applies LSTMs, uncertainty estimation and knowledge distillation to water desalination.

**Author:** Dana Al Mounayer

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)

## Repository structure

```
.
├── labs/          # Lab notebooks, one folder per lab
├── lectures/      # Lecture notes
└── project/       # Course project: LABEEB (code, notebook, results, paper, poster, video)
```

## Labs

| # | Lab | Topics | Tools |
|---|-----|--------|-------|
| 1 | [Logistic Regression with a Neural Network Mindset](labs/Lab1/DL_Lab1.ipynb) | Cat vs. non-cat image classifier, sigmoid, cost, gradient descent | NumPy |
| 2 | [Planar Data Classification with One Hidden Layer](labs/Lab2/DL_Lab2.ipynb) ([slides](labs/Lab2/Lab%202%20ppt.pptx)) | First neural network, forward and backward propagation, non-linear decision boundaries | NumPy, scikit-learn |
| 3 | [Weight Initialization](labs/Lab3/DL_Lab3.ipynb) | Zero, large random and He initialization compared | NumPy |
| 4 | [Regularization](labs/Lab4/DL_Lab4.ipynb) | Overfitting, L2 regularization and Dropout from scratch | NumPy |
| 5 | [CNN Applications](labs/Lab5/DL_Lab5.ipynb) | Smile detection (Sequential API) and sign-language digits (Functional API) | TensorFlow, Keras |
| 6 | [Car Detection with YOLO](labs/Lab6/DL_Lab6.ipynb) | YOLOv2 output decoding, score filtering, non-max suppression | TensorFlow |
| 7 | [Image Segmentation with U-Net](labs/Lab7/DL_Lab7.ipynb) | Semantic segmentation of self-driving car camera images | TensorFlow, Keras |
| 8 | [RNN, GRU and LSTM](labs/Lab8/DL_Lab8.ipynb) | RNN cells, gating, recurrent models in Keras, character-level text generation | NumPy, Keras |

## Lectures

- [Introduction to Deep Learning](lectures/Introduction%20to%20DL.docx)
- [Chapter 1, Lecture 1](lectures/Chapter%201%20Lecture%201.html)
- [Chapter 1, Lecture 2](lectures/Chapter%201%20Lecture%202.html)
- [Chapter 1, Lecture 3](lectures/Chapter%201%20Lecture%203.html)

## Project: LABEEB (لبيب)

**Adaptive tiny deep learning for smart water desalination.** Team project with Jwdee Alamam. Full project files are in [`project/`](project/) (a copy of the team repo [JudyAlimam/LABEEB](https://github.com/JudyAlimam/LABEEB)).

Off-grid desalination plants run on intermittent renewable energy, so their AI must be accurate yet frugal. LABEEB acts as a **virtual flow sensor**: it estimates the current fresh-water (permeate) flow of a reverse-osmosis unit from 7 other sensors, as a backup and check for the real flow meter. A tiny model answers every request, and a larger model is called only when the tiny one is unsure.

- **M0, baseline:** a deterministic LSTM (91k parameters).
- **M1, uncertainty:** the same LSTM with MC Dropout (10 passes), so each estimate comes with an uncertainty.
- **M2, TinyDL:** a tiny LSTM (5.8k parameters) distilled from M1, keeping MC Dropout.
- **LABEEB:** run M2; if its uncertainty is above a threshold, call M1.
- **Energy-aware scheduler:** part of the long-term design, not evaluated yet.

**Results (grouped 5-fold cross-validation over all 30 files, 3 seeds):** LABEEB matches always using M1 (RMSE 0.164 vs 0.163 L/min) with **55% lower latency** (1.60 vs 3.58 ms on one CPU core), and its uncertainty routing beats random routing on 21–27 of 30 files. The plain baseline M0 is still the most accurate and fastest model (0.142 L/min, 0.94 ms).

Data: NREL *Experimental Wave Desalination Data with Variable Feed and Pressure Input* (2025). Tools: Python, PyTorch, Google Colab.

| File | Description |
|------|-------------|
| [Project README](project/README.md) | Overview, full results and how to run |
| [Paper (IEEE format)](project/docs/paper/main.pdf) | Full paper with cross-validation results ([LaTeX source](project/docs/paper/)) |
| [Poster](project/docs/final/Final_Poster.pdf) | Final project poster |
| [Video demo](project/video/LABEEB_Demo.mp4) | 1.5 min demo |
| [Colab notebook](project/notebooks/LABEEB_cross_validation.ipynb) | Runs the whole cross-validation pipeline (T4 GPU, about 2-3 h) |
| [Results](project/results/cv_summary/) | All result tables: models, per file, routing tests, latency |
| [AI Day poster](project/docs/final/AI_Day_Poster.pdf) | Poster for the AI Day, with the final results |

## Running the notebooks

1. Open a notebook in [Google Colab](https://colab.research.google.com/) (File › Open notebook › GitHub) or clone the repo and run `jupyter lab`.
2. Labs 1 to 4 need only NumPy and Matplotlib. Labs 5 to 8 need TensorFlow, which Colab already has.
3. Labs 6 and 7 read their model and image data from Google Drive (`My Drive/ML_Labs/Lab6` and `Lab7`), as described at the top of each notebook.
