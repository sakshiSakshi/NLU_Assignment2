# _ Overview_
 This repository contains solutions for **Assignment 2**, covering:

1. **Character-Level Name Generation**
2. **Word Embeddings using Word2Vec**

The Word embeddings code aims to:

Collect text data from IIT Jodhpur's official web pages, academic regulations, faculty profiles, and research papers.
- Preprocess the text by cleaning, tokenizing, removing stopwords, and filtering rare words.
- Train two Word2Vec models – CBOW and Skip-gram – with negative sampling, exploring different hyperparameters.
- Evaluate the embeddings using nearest neighbor queries, analogy solving, and visualizations (PCA / t‑SNE).
**_All code is written in Python_** and packaged as a colab notebook for easy experimentation.
- The code requires the following Python libraries:
- numpy
- matplotlib
- scikit-learn
- PyPDF2
- beautifulsoup4
- wordcloud
- nltk (optional – a fallback list of stopwords is provided if not installed)

**You can install all dependencies with:**
pip install numpy matplotlib scikit-learn PyPDF2 beautifulsoup4 wordcloud nltk

# Dataset Preparation (Word Enmbeddings)
The notebook begins by scraping HTML pages and downloading PDFs from the specified URLs. It then:
Extracts and cleans text using BeautifulSoup and PyPDF2.
Preprocesses the text (lowercasing, removing non-alphabetic characters, tokenization).
Removes stopwords (using NLTK or a built‑in list) and filters words with frequency < 2.
Displays dataset statistics and a word cloud.
The final preprocessed corpus is saved as preprocessed_corpus.txt.
_Note:_ The code includes fallback stopwords in case NLTK is not installed. If you are behind a firewall, you may need to adjust the URLs or use local files.
*Data is collected from:*
- IIT Jodhpur official website
- Academic regulations
- Faculty profiles
- Course syllabus
- Announcements & newsletters
**Corpus is built inside the code optionally we can also download the corpus from the code and load it externally.**
# Results:
The notebook outputs:
Dataset statistics (number of tokens, vocabulary size).
Training losses for each epoch.
Nearest neighbour tables for selected words.
Analogy results for both CBOW and Skip‑gram.
PCA and t‑SNE plots (displayed inline).
# Acknowledgements
The corpus was collected from publicly available IIT Jodhpur web pages and documents for educational purposes. The Word2Vec implementation follows the original papers by Mikolov et al.
_For any questions or issues, please open an issue on GitHub_

# Problem 2: file 2 : Character-Level Name Generation
This file contains a character‑level name generation model using a recurrent neural network (RNN) with LSTM cells. 
The model learns the patterns of names from a training dataset and generates new, original names character by character. 
It is a classic example of text generation at the character level, suitable for generating names, words, or even short sequences.
# Requirements
The code is written in Python and requires the following libraries:
numpy
pytorch
matplotlib (optional, for plotting loss curves)
You can install them with:
pip install numpy matplotlib
or use pip install -r requirements.txt

Make sure to load the TrainingNames data first.

#Expected Outputs
During training, you will see:
Loss values per epoch.
Example generated names after each epoch (if validation set is used).
After training, the model will produce names like: sakshi, vidushi etc. some names will be meaningful

