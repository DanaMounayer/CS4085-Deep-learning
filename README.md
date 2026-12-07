# CS4085 · Deep Learning

Coursework for **CS4085 Deep Learning** at **Effat University**, College of Engineering (Fall 2026, instructor Dr. Naila Marir).

The labs start with neural networks written from scratch in NumPy (forward and backward propagation, initialization, regularization) and move on to TensorFlow/Keras for CNNs, object detection, image segmentation and recurrent networks.

**Author:** Dana Al Mounayer

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)

## Repository structure

```
.
├── labs/          # Lab notebooks, one folder per lab
├── assessments/   # Lab quiz
├── lectures/      # Lecture notes
└── project/       # Course project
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

## Assessments

| Item | Topics |
|------|--------|
| [Lab Quiz 2](assessments/DL_Quiz2.ipynb) | Hands-on quiz on a personal image dataset |

## Lectures

- [Introduction to Deep Learning](lectures/Introduction%20to%20DL.docx)
- [Chapter 1, Lecture 1](lectures/Chapter%201%20Lecture%201.html)
- [Chapter 1, Lecture 2](lectures/Chapter%201%20Lecture%202.html)
- [Chapter 1, Lecture 3](lectures/Chapter%201%20Lecture%203.html)

## Project

The course project is in the [`project/`](project/) folder.

## Running the notebooks

1. Open a notebook in [Google Colab](https://colab.research.google.com/) (File › Open notebook › GitHub) or clone the repo and run `jupyter lab`.
2. Labs 1 to 4 need only NumPy and Matplotlib. Labs 5 to 8 need TensorFlow, which Colab already has.
3. Labs 6 and 7 read their model and image data from Google Drive (`My Drive/ML_Labs/Lab6` and `Lab7`), as described at the top of each notebook.
