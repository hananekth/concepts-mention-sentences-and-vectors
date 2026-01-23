# Concept Mention Sentences and Vectors

A comprehensive toolkit for extracting sentences mentioning specific concepts from Wikipedia and PubMed, and generating contextual embeddings using transformer models. This project enables researchers to build concept-grounded representations from large text corpora.

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.0+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
  - [1. Extract Sentences from Wikipedia](#1-extract-sentences-from-wikipedia)
  - [2. Extract Sentences from PubMed](#2-extract-sentences-from-pubmed)
  - [3. Extract Sentences from Custom Corpus](#3-extract-sentences-from-custom-corpus)
  - [4. Generate Concept Embeddings](#4-generate-concept-embeddings)
  - [5. Aggregate Embeddings](#5-aggregate-embeddings)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Examples](#examples)
- [Citation](#citation)
- [License](#license)

## 🎯 Overview

This toolkit provides a complete pipeline for:
1. **Sentence Extraction**: Automatically collect sentences containing specific concepts from Wikipedia and PubMed
2. **Contextual Embeddings**: Generate word-in-context embeddings using pre-trained language models (BERT, MirrorWIC)
3. **Concept Representation**: Create robust concept representations by averaging embeddings across multiple contexts

## ✨ Features

- **Multi-Source Extraction**: Extract sentences from Wikipedia API and PubMed (via Entrez)
- **Flexible Corpus Processing**: Process custom Wikipedia dumps or text corpora
- **POS Tagging**: Intelligent noun detection with NLTK for accurate concept identification
- **Transformer Embeddings**: Generate embeddings using any HuggingFace transformer model
- **Batch Processing**: Efficient batch processing for large-scale concept extraction
- **Layer Selection**: Customize which transformer layers to use for embeddings
- **Missing Word Tracking**: Automatically track concepts with insufficient context

## 🔧 Installation

### Prerequisites

```bash
Python 3.7 or higher
```

### Clone the Repository

```bash
git clone https://github.com/hananekth/concepts-mention-sentences-and-vectors.git
cd concepts-mention-sentences-and-vectors
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
```txt
torch>=1.0.0
transformers>=4.0.0
biopython>=1.78
nltk>=3.5
numpy>=1.19.0
requests>=2.25.0
tqdm>=4.50.0
```

### Download NLTK Resources

```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
```

## 🚀 Usage

### 1. Extract Sentences from Wikipedia

Extract sentences mentioning a specific word from Wikipedia articles:

```python
python src/find_wiki_sents.py
```

**Configuration:**
- Modify the `word` variable in the script to your target concept
- Adjust `srlimit` to control how many articles to search
- Output: `{word}.txt` with up to 500 sentences

**Example:**
```python
word = "accordion"  # Change to your concept
```

### 2. Extract Sentences from PubMed

Extract sentences from PubMed abstracts using the Entrez API:

```python
python src/get_pubmed_sentences.py
```

**Important:** 
- Set your email in `Entrez.email` for NCBI API access
- Modify the `term` variable to your concept of interest
- Output: `sentences_of_ccam_1.txt`

**Configuration:**
```python
Entrez.email = 'your_email@example.com'  # Required by NCBI
term = 'brain'  # Your search term
```

### 3. Extract Sentences from Custom Corpus

Extract sentences from a large corpus (e.g., Wikipedia dump) with noun filtering:

```bash
python src/extract_sentences.py \
    -n nouns.txt \
    -c corpus.txt \
    -o output_directory \
    -f missing_words.txt
```

**Parameters:**
- `-n, --nfile`: File containing target nouns (one per line)
- `-c, --cfile`: Corpus file path
- `-o, --odir`: Output directory for sentence files
- `-f, --fmissword`: File to save words with no matches

**Input Format:**
- `nouns.txt`: One concept per line
- `corpus.txt`: Tab-separated (sentence\tmetadata) or plain text

**Features:**
- Filters sentences by max length (default: 64 words)
- POS tagging to verify noun usage
- Handles multi-word concepts with underscores (e.g., `hot_dog`)
- Extracts up to 500 sentences per concept

### 4. Generate Concept Embeddings

Generate contextual embeddings from extracted sentences using transformer models:

```bash
python src/extract_mv_from_mirrorwic_update.py \
    -sent_path mcrae_sents \
    -w_file concepts.txt \
    -max_seq_len 128 \
    -start_layer 9 \
    -end_layer 13 \
    -out_path mv_mirrorwic \
    -model cambridgeltl/mirrorwic-bert-base-uncased \
    -batch_size 32
```

**Parameters:**
- `-sent_path`: Directory containing sentence files (one `.txt` file per concept)
- `-w_file`: List of concepts to process
- `-max_seq_len`: Maximum sequence length (default: 128)
- `-start_layer`: First layer to average (default: 9)
- `-end_layer`: Last layer to average (default: 13)
- `-out_path`: Output directory for `.pt` files
- `-model`: HuggingFace model name or path
- `-batch_size`: Batch size for processing (default: 32)

**Sentence Format:**
Each sentence should mark the target concept with brackets:
```
The [ accordion ] is a musical instrument.
```

**Output:**
- Individual `.pt` files per concept containing embeddings for each sentence
- `mirrowwic.npy` with averaged embeddings for all concepts

### 5. Aggregate Embeddings

Average embeddings across all contexts to create final concept representations:

```python
python src/average_and_add_all_pt.py
```

**Input:** Directory with `.pt` files (one per concept)
**Output:** `mirrorwic.pt` with shape `[num_concepts, embedding_dim]`

**Example:**
```python
# Loads all .pt files from 'mv_mirrorwic/' directory
# Each file contains sentence embeddings of shape [num_sentences, 768]
# Averages to create [num_concepts, 768] tensor
```

### 6. Utility: Check Missing Sentences

Copy sentence files and track missing concepts:

```python
python src/missing_sents.py
```

Reads from `abstract.txt` and checks if corresponding sentence files exist in `sents_500/`.

## 📁 Project Structure

```
concepts-mention-sentences-and-vectors/
│
├── src/
│   ├── find_wiki_sents.py              # Extract sentences from Wikipedia API
│   ├── get_pubmed_sentences.py         # Extract sentences from PubMed
│   ├── extract_sentences.py            # Extract from custom corpus with POS tagging
│   ├── extract_mv_from_mirrorwic_update.py  # Generate embeddings with transformers
│   ├── average_and_add_all_pt.py       # Aggregate embeddings across contexts
│   └── missing_sents.py                # Check for missing sentence files
│
├── README.md
└── requirements.txt
```

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | Deep learning framework for embeddings |
| `transformers` | HuggingFace models (BERT, RoBERTa, etc.) |
| `biopython` | PubMed API access via Entrez |
| `nltk` | Sentence tokenization and POS tagging |
| `numpy` | Numerical operations |
| `requests` | Wikipedia API calls |
| `tqdm` | Progress bars |

## 📊 Examples

### Example Workflow

```bash
# Step 1: Create a list of concepts
echo -e "apple\norange\nbanana" > fruits.txt

# Step 2: Extract Wikipedia sentences
python src/find_wiki_sents.py  # Modify 'word' variable first

# Step 3: Extract from custom corpus
python src/extract_sentences.py -n fruits.txt -c wiki_corpus.txt -o fruit_sents

# Step 4: Generate embeddings
python src/extract_mv_from_mirrorwic_update.py \
    -sent_path fruit_sents \
    -w_file fruits.txt \
    -out_path fruit_embeddings

# Step 5: Aggregate to final representations
python src/average_and_add_all_pt.py
```

### Expected Output

**Sentence File (`apple.txt`):**
```
the [ apple ] is a fruit that grows on trees.
she ate a red [ apple ] for breakfast.
[ apple ] pie is a popular dessert.
...
```

**Embedding File (`apple.pt`):**
```python
torch.Size([500, 768])  # 500 sentences × 768 dimensions
```

**Final Aggregate (`mirrorwic.pt`):**
```python
torch.Size([3, 768])  # 3 concepts × 768 dimensions
```

## 🔬 Use Cases

- **Semantic Similarity**: Compare concepts using cosine similarity
- **Concept Grounding**: Ground abstract concepts in real-world contexts
- **Domain Adaptation**: Create domain-specific concept representations
- **Few-Shot Learning**: Use concept embeddings as priors
- **Lexical Semantics**: Study word meaning in context

## 🛠️ Configuration Tips

### For Large-Scale Processing

1. **Memory Management**: Reduce `batch_size` if you encounter OOM errors
2. **GPU Usage**: The script automatically detects and uses CUDA if available
3. **Layer Selection**: Layers 9-12 typically work best for semantic tasks
4. **Sentence Limits**: Increase from 500 if you need more robust representations

### Model Selection

Popular models to try:
- `bert-base-uncased`: General purpose
- `cambridgeltl/mirrorwic-bert-base-uncased`: Word-in-context specialized
- `roberta-base`: More robust training
- `allenai/scibert_scivocab_uncased`: Scientific text

## ⚠️ Important Notes

1. **PubMed API**: Set `Entrez.email` to comply with NCBI guidelines
2. **Rate Limiting**: Add delays when scraping Wikipedia at scale
3. **Sentence Marking**: Ensure concepts are marked with `[ ]` brackets
4. **File Naming**: Concept files should be `{concept}.txt` (lowercase)
5. **GPU Memory**: 16GB+ recommended for large batch sizes

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on GitHub.

## 🙏 Acknowledgments

- HuggingFace for the Transformers library
- NCBI for PubMed API access
- Wikipedia for their open API
- NLTK team for NLP tools

---

**Note:** This toolkit is designed for research purposes. Please respect API rate limits and terms of service when extracting data from Wikipedia and PubMed. 
