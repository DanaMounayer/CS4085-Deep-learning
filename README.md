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
└── project/       # Course project: LABEEB (code, notebooks, results, report, poster, video)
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

**Adaptive tiny deep learning for smart water desalination.** Team project with Jwdee Alamam. Full project files are in [`project/`](project/) (copied from the team repo [JudyAlimam/LABEEB](https://github.com/JudyAlimam/LABEEB)).

Desalination plants need accurate, low-cost predictions of permeate flow (freshwater output), but large models cost time and energy that remote, renewable-powered sites may not have. LABEEB predicts permeate flow from a short window of sensor readings using a small model for routine predictions, and only calls a larger model when its uncertainty is high.

- **M0, baseline:** an LSTM that predicts permeate flow.
- **M1, uncertainty:** the same LSTM with MC Dropout, so each prediction comes with an uncertainty estimate.
- **M2, TinyDL:** a smaller student LSTM trained by knowledge distillation from M1, keeping MC Dropout.
- **Adaptive model selection:** M2 answers when it is confident, otherwise LABEEB escalates to M1.
- **Resource-aware scheduling:** a rule-based scheduler picks a simulated computing node from battery level, renewable energy, workload and capacity.

**Results (validation, 3 seeds):** M2 is 15.8× smaller than M1, and LABEEB stays within 4.4% of M1's error while sending only 20% of inputs to M1, making it 47% faster with 74% fewer MACs.

Data: NREL's experimental reverse-osmosis dataset, split by experiment file. Tools: Python, PyTorch, Google Colab.

| File | Description |
|------|-------------|
| [Project README](project/README.md) | Overview, results, contributions and how to run |
| [Final report](project/docs/Final%20Report.pdf) | Full paper (ACL format) with test-set results and error analysis |
| [Poster](project/docs/Final%20Poster.pdf) | Final project poster |
| [AI Day poster](project/docs/AI%20Day%20Poster.pdf) | Poster presented at the AI Day |
| [Video demo](https://drive.google.com/file/d/14Kmmq1lRtkXpZm8enIC4NkdDJgfezRdd/view) | 1.5 min demo on Google Drive ([file in repo](project/video/LABEEB_Demo.mp4)) |
| [Colab notebooks](project/notebooks/) | Data check, training M0/M1/M2, profiling, evaluation, test set |
| [Results](project/results/) | Metrics and figures for every model |
| [Proposal](project/docs/LABEEB__Item1_Proposal.pdf) | Motivation, related work, research question, method, hypotheses and experiment plan |

## Running the notebooks

1. Open a notebook in [Google Colab](https://colab.research.google.com/) (File › Open notebook › GitHub) or clone the repo and run `jupyter lab`.
2. Labs 1 to 4 need only NumPy and Matplotlib. Labs 5 to 8 need TensorFlow, which Colab already has.
3. Labs 6 and 7 read their model and image data from Google Drive (`My Drive/ML_Labs/Lab6` and `Lab7`), as described at the top of each notebook.
