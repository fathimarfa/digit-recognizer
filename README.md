# Handwritten Digit Recognizer

A machine learning project that recognizes handwritten digits using image classification techniques. This project is trained on the MNIST dataset and can accurately predict digits from handwritten image inputs using a neural network model.

---

##  Overview

The Handwritten Digit Recognizer is a deep learning-based application that identifies digits (0–9) from grayscale handwritten images. The model is trained using the MNIST dataset containing thousands of labeled digit images.

This project demonstrates:
- Image preprocessing
- Neural network training
- Digit classification
- Model evaluation
- Prediction on custom handwritten inputs
- Interactive Streamlit web app integration

---

##  Features

- Train a handwritten digit recognition model
- Predict digits from custom drawings/images
- Interactive Streamlit interface
- High accuracy classification
- Confusion matrix visualization
- Beginner-friendly implementation
- Model saving and loading support

---

## 🛠️ Technologies Used

- Python
- NumPy
- Matplotlib
- TensorFlow / Keras
- Scikit-learn
- Streamlit
- Pillow

---

## 📂 Project Structure

```bash
Handwritten-Digit-Recognizer/
│
├── app.py
├── train.py
├── predict.py
├── model/
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

This project uses the MNIST dataset, which contains:
- 70,000 handwritten digit images
- 28x28 grayscale images
- Digits from 0 to 9

The dataset is automatically loaded using TensorFlow/Keras.

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Handwritten-Digit-Recognizer.git
```

### 2. Navigate to Project Folder

```bash
cd Handwritten-Digit-Recognizer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

##  Usage

### Train the Model

```bash
python train.py
```

### Run Prediction Script

```bash
python predict.py
```

### Launch Streamlit App

```bash
streamlit run app.py
```

---

## 🧠 Model Architecture

The project uses a Neural Network / CNN architecture with:
- Input Layer
- Hidden Dense Layers
- ReLU Activation
- Softmax Output Layer

Training configuration:
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy

---

## 📈 Results

- Achieved high accuracy on the MNIST test dataset
- Successfully predicts handwritten digits from custom inputs
- Visualized performance using confusion matrix

---

## 🔮 Future Improvements

- Improve accuracy using advanced CNN models
- Add real-time webcam digit recognition
- Deploy using Streamlit Cloud or Render
- Add support for multiple handwritten characters

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch
3. Commit your changes
4. Push to your branch
5. Open a Pull Request

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

Developed by Fathima Arfa

---

## ⭐ Support

If you liked this project:
- Star the repository
- Fork the project
- Share your feedback
