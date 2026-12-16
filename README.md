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
├── notes/         # Notes
└── project/       # Course project LABEEB: paper, posters, video, notebook, code, results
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

## Notes

- [Introduction to Deep Learning](notes/Introduction%20to%20DL.docx): machine learning vs. deep learning

## Project: LABEEB (لبيب)

**LABEEB: Adaptive Tiny Deep Learning for Smart Water Desalination.** Team project with Jwdee Alamam, supervised by Dr. Naila Marir. All project files are in [`project/`](project/), a copy of the team repo [JudyAlimam/LABEEB](https://github.com/JudyAlimam/LABEEB).

**Idea.** Off-grid desalination plants run on limited renewable energy, so their AI must be accurate and cheap to run. LABEEB is a **virtual flow sensor**: it estimates the current fresh-water (permeate) flow of a reverse-osmosis unit from 7 other sensors, as a backup and check for the real flow meter. A tiny model answers every request, and a larger model is called only when the tiny one is unsure.

| Model | What it is | Parameters |
|-------|------------|-----------:|
| M0 | Baseline LSTM, one pass | 91k |
| M1 | Same LSTM with MC Dropout (10 passes), gives an uncertainty | 91k |
| M2 | Tiny LSTM distilled from M1, with MC Dropout | 5.8k |
| LABEEB | Run M2; if its uncertainty is above a threshold, call M1 | 97k (both) |

**Data.** NREL *Experimental Wave Desalination Data with Variable Feed and Pressure Input* (2025): 30 files, 240,041 readings.

**Results** (grouped 5-fold cross-validation by file, 3 seeds; latency on one CPU core):

| Model | Test RMSE (L/min) | Latency |
|-------|------------------:|--------:|
| **M0** | **0.142** | 1.00 ms |
| M1 | 0.163 | 3.25 ms |
| M2 | 0.168 | 1.10 ms |
| **LABEEB** | 0.164 | 1.66 ms |

- LABEEB keeps M1's accuracy with **49% lower latency**, and its uncertainty routing beats random routing on 21–27 of 30 files.
- Under unseen ocean-wave conditions the uncertainty barely tracks the error, so routing is close to random there.
- The plain baseline **M0 is still the most accurate** model and is faster than LABEEB.
- The energy-aware scheduler is future work and was not evaluated.

| File | Description |
|------|-------------|
| [Paper (IEEE format)](project/docs/LABEEB_Paper.pdf) | Full paper |
| [Poster](project/docs/Final_Poster.pdf) · [AI Day poster](project/docs/AI_Day_Poster.pdf) | Final posters |
| [Video demo](https://drive.google.com/file/d/1kyU2Q0AlvGZ_MA1FH_ZmztErjzXZWGg5/view) | 1.5 min demo on Google Drive ([file in repo](project/video/LABEEB_Demo.mp4)) |
| [Colab notebook](project/notebooks/LABEEB_cross_validation.ipynb) | The whole pipeline, with outputs |
| [Results](project/results/cv_summary/) | All result tables |
| [Project README](project/README.md) | Full results and details |

## Running the notebooks

1. Open a notebook in [Google Colab](https://colab.research.google.com/) (File › Open notebook › GitHub) or clone the repo and run `jupyter lab`.
2. Labs 1 to 4 need only NumPy and Matplotlib. Labs 5 to 8 need TensorFlow, which Colab already has.
3. Labs 6 and 7 read their model and image data from Google Drive (`My Drive/ML_Labs/Lab6` and `Lab7`), as described at the top of each notebook.
4. LABEEB: open [`project/notebooks/LABEEB_cross_validation.ipynb`](project/notebooks/LABEEB_cross_validation.ipynb) in Colab with a T4 GPU and run all cells (about 2–3 hours). It downloads the dataset itself.
