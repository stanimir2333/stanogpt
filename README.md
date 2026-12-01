# 🤖 StanoGPT

**A tiny language model built from scratch using Python and PyTorch.**

StanoGPT is an experimental, character-level Transformer language model. Its goal is to learn text patterns and generate text based on its training data.

This project is built for learning about AI, neural networks, and Large Language Models.

## ✨ Features

- Custom Transformer architecture.
- Built with Python and PyTorch.
- Character-level tokenization.
- GPU acceleration with CUDA when available.
- Train using your own text dataset.
- Generate text through an interactive chat interface.
- Small model with approximately 3 million parameters.
- Experimental Android support through Termux.

## 📂 Project Structure

```text
StanoGPT/
├── chat.py          # Chat interface
├── train.py         # Model training script
├── gpu.py           # GPU-related utilities
├── input.txt        # Training dataset
├── stanogpt.pth     # Trained model checkpoint
├── .gitignore
└── README.md
```

## 💻 Requirements

- Python 3.10 or newer
- PyTorch
- Git
- NVIDIA GPU (optional)

A GPU is recommended for faster training, but CPU execution is also possible.

## 📥 Installation

### 1. Clone the repository

```bash
git clone https://github.com/stanimir2333/stanogpt
cd stanogpt
```


### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch

```bash
pip install torch
```

For NVIDIA GPU acceleration, install a PyTorch build compatible with your CUDA setup. See the official installation guide:

https://pytorch.org/get-started/locally/

## 🚀 Running StanoGPT

To start the chatbot:

```bash
python chat.py
```

The program loads the trained model from `stanogpt.pth`.

Make sure the checkpoint exists in the project directory.

## 🧠 Training Your Own Model

StanoGPT can learn from your own text.

1. Open `input.txt`.
2. Add your training material.
3. Save the file.
4. Run the training script:

```bash
python train.py
```

The training script creates a new model checkpoint.

**Important:** The current training script initializes a new model. Running it again starts training from scratch rather than continuing the previous training.

The tokenizer is built from the dataset. If you add new characters, the model must be trained again with the updated vocabulary.

## ⚙️ Model Configuration

The Transformer architecture uses several important parameters:

| Parameter | Description |
|---|---|
| `n_embd` | Embedding dimension |
| `n_head` | Number of attention heads |
| `n_layer` | Number of Transformer layers |
| `block_size` | Maximum context length |
| `batch_size` | Number of training samples per batch |
| `learning_rate` | Training learning rate |
| `max_iters` | Number of training iterations |
| `dropout` | Regularization |

**Important:** `n_embd` must be divisible by `n_head`.

Changing the architecture requires training a compatible checkpoint.

## 📱 Android Support

Running StanoGPT on Android through Termux is VERY experimental.

The intended setup is:

- Termux
- Python
- A compatible PyTorch installation
- The StanoGPT source code and checkpoint

Android support is not guaranteed yet. CPU inference may be slower than on a desktop.

## ⚠️ Limitations

StanoGPT is a very small experimental language model.

- It has approximately 3 million parameters.
- It uses character-level tokenization.
- Its knowledge depends on its training dataset.
- It may produce incorrect or meaningless text.
- It is not comparable to modern large language models.
- It does not have internet access or built-in real-time knowledge.

This project is mainly an educational experiment.

## 🛠️ Technologies

- Python
- PyTorch
- Transformer architecture
- CUDA (optional)
- Git

## 📜 License

Add your chosen open-source license here. For example, MIT.

## ❤️ About

StanoGPT is a personal AI experiment created to explore how language models work.

The project is developed from scratch for educational purposes.

