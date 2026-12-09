# ✍️ Handwritten Digit Classification

## 📌 Project Overview

The **Handwritten Digit Classification** project is a Deep Learning-based application developed using Python, TensorFlow, and Keras.

The main objective of this project is to recognize handwritten digits (0–9) using an Artificial Neural Network (ANN) trained on the MNIST dataset.

The application allows users to draw handwritten digits on a digital canvas. The trained model analyzes the drawing and predicts which digit has been written.

This project demonstrates how Deep Learning can be used in image recognition and pattern classification.

## ✨ Features

- **Interactive Drawing Canvas:** Draw digits directly using a mouse.
- **Digit Recognition:** Recognizes handwritten digits from 0 to 9.
- **Deep Learning Model:** Uses an ANN built with TensorFlow and Keras.
- **Instant Prediction:** Displays the predicted digit.
- **Image Processing:** Processes handwritten input before prediction.
- **User-Friendly Interface:** Simple and interactive Streamlit application.

## 🛠️ Technologies Used

- **Python** – Programming language
- **TensorFlow** – Deep Learning framework
- **Keras** – Neural Network development
- **NumPy** – Numerical operations
- **Streamlit** – Web application development
- **MNIST Dataset** – Handwritten digit dataset

## 📊 Dataset Information

This project uses the **MNIST (Modified National Institute of Standards and Technology) dataset**.

The dataset contains:

- 60,000 training images
- 10,000 testing images
- Image size: 28 × 28 pixels
- 10 digit classes (0–9)
- Grayscale handwritten digit images

## 🧠 Model Architecture

The project uses an Artificial Neural Network (ANN) with the following architecture:

1. Input Layer – Accepts handwritten digit images.
2. Flatten Layer – Converts image data into a one-dimensional array.
3. Dense Layer – 128 neurons with ReLU activation.
4. Dropout Layer – Helps reduce overfitting.
5. Dense Layer – 64 neurons with ReLU activation.
6. Dropout Layer – Helps improve generalization.
7. Dense Layer – 32 neurons with ReLU activation.
8. Output Layer – 10 neurons for digit classification.

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Aditi-Bhosale29/Handwritten_Digit_Classification.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Handwritten_Digit_Classification
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Open in Browser

After running the command, Streamlit will provide a local URL.

Open the URL in your browser to access the Handwritten Digit Classification application.

## 🔍 How It Works

1. Open the Handwritten Digit Classification application.
2. Draw a digit between 0 and 9 on the drawing canvas.
3. Click the prediction button.
4. The application processes the handwritten image.
5. The trained ANN model analyzes the input.
6. The predicted digit is displayed on the screen.

## 🎯 Project Objective

The objective of this project is to develop an intelligent handwritten digit recognition system using Deep Learning.

It demonstrates how Artificial Neural Networks can learn patterns from image data and classify handwritten digits automatically.

## 🚀 Future Improvements

- Improve prediction accuracy.
- Add image upload functionality.
- Display prediction confidence.
- Extend recognition to handwritten alphabets.
- Develop a mobile-friendly application.
- Explore Convolutional Neural Networks (CNNs).

## ⚠️ Disclaimer

This project is developed for educational and learning purposes. It demonstrates the use of Deep Learning techniques for handwritten digit recognition.

## 👩‍💻 Author

**Aditi Bhosale**

GitHub: [Aditi-Bhosale29](https://github.com/Aditi-Bhosale29)

---

⭐ If you find this project useful, consider giving the repository a star!
