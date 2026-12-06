---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [text-cleaning-and-regular-expressions]
est_hours: 3
sources: [Jurafsky and Martin - Speech and Language Processing 3rd ed draft - words and tokens chapter, Manning Raghavan and Schutze - Introduction to Information Retrieval ch 2 and 5, Sennrich Haddow and Birch - Neural Machine Translation of Rare Words with Subword Units - ACL 2016, Kudo and Richardson - SentencePiece - EMNLP 2018, https://unicode.org/reports/tr15/]
---

# Text Preprocessing and Tokenization

Every text model sees the world through its tokenizer.
Preprocessing decides which differences in the raw characters the model is allowed to notice, so it is a modeling decision, not housekeeping.

## TL;DR

- Normalize Unicode (NFC, or NFKC for search) before anything else, or visually identical strings become different tokens.
- Word tokenization is a set of rules about punctuation, contractions, numbers and hyphens; pick them for the task and keep them identical at training and serving time.
- Word frequencies are Zipfian and vocabularies never stop growing (Heaps' law), so any fixed word vocabulary leaves out-of-vocabulary (OOV) words on new text.
- Subword tokenizers (BPE, WordPiece, Unigram) learn a fixed vocabulary from frequent fragments, so nothing is OOV and frequent words stay whole.
- Stemming and lemmatization shrink the vocabulary for sparse models; transformers do not need them.
- Stop-word removal deletes "not": never remove stop words for sentiment, intent or any task where function words carry the label.

## Learning objectives

- Normalize text with Unicode normalization forms and case folding, and explain when each is lossy.
- Write and critique a rule-based word tokenizer.
- Measure Zipf and Heaps behavior on a corpus and explain what they imply for vocabulary size and OOV rate.
- Implement byte-pair encoding training and encoding, and measure tokens per word against the number of merges.
- Decide, per task and model family, whether to stem, lemmatize, lowercase or remove stop words.

## Core concepts

### The preprocessing pipeline

```mermaid
flowchart LR
    A[Raw bytes] --> B[Decode to Unicode text]
    B --> C[Normalize: NFC or NFKC, case folding]
    C --> D[Clean: markup, URLs, whitespace]
    D --> E{Model family}
    E -- sparse: BoW, TF-IDF --> F[Word tokenize, n-grams, optional stemming]
    E -- neural: transformer --> G[Pretrained subword tokenizer, untouched text]
    F --> H[Vocabulary and ids]
    G --> H
```

The two branches matter.
For bag-of-words models you engineer the tokens yourself.
For a pretrained transformer you must use the tokenizer it was trained with, on text cleaned no more aggressively than its pretraining text was; lowercasing input for a cased model throws away signal the model expects.

Regex-level cleaning (whitespace, markup, extracting fields) is covered in [Text Cleaning and Regular Expressions](../04-Data-Acquisition-and-Wrangling/08-Text-Cleaning-and-Regular-Expressions.md); this note starts where that one ends.

### Unicode normalization and case folding

A Unicode string is a sequence of code points, and the same visible text can have several encodings.
"e with an acute accent" is either one precomposed code point (U+00E9) or "e" plus a combining accent (U+0301).
The Unicode standard (UAX #15) defines four normalization forms:

| Form | What it does | Use it for |
| :--- | :--- | :--- |
| NFC | Canonical composition: combine base plus accent where a precomposed character exists | Default storage and comparison |
| NFD | Canonical decomposition | Stripping accents (decompose, drop combining marks) |
| NFKC | Compatibility composition: also folds ligatures, full-width forms, superscripts | Search, matching, deduplication |
| NFKD | Compatibility decomposition | Aggressive accent and form folding |

Case folding (`str.casefold()` in Python) is lowercasing designed for caseless matching: it maps German "Strasse" written with the sharp s to "strasse", which `lower()` does not.

> [!warning] Normalization is lossy on purpose
> NFKC turns "2" in superscript into "2" and full-width digits into ASCII digits.
> That is what you want for search and what you do not want for a chemistry or math corpus.
> Decide once, document it, and apply the same function in training and in serving.

### Word tokenization

Whitespace splitting leaves punctuation glued to words ("service,"), and letters-only regexes shred contractions, names and prices.
A practical rule-based tokenizer encodes decisions about:

- **Punctuation**: split it off as its own token, but keep it; "?" is a signal for intent classification.
- **Contractions**: keep "didn't" whole, or split into "did" and "n't" (the Penn Treebank convention).
- **Numbers and currency**: keep "$12.50" as one token, or map all numbers to a placeholder such as `<num>` to shrink the vocabulary.
- **Hyphens and apostrophes inside words**: "e-mail", "O'Neil".
- **Abbreviations**: "Dr." is not a sentence end.

Languages without spaces (Chinese, Japanese, Thai) need a statistical segmenter, which is one reason subword tokenizers that treat whitespace as an ordinary symbol (SentencePiece) took over multilingual work.

### Zipf's and Heaps' laws

Rank words by frequency.
**Zipf's law** says frequency is roughly inversely proportional to rank:

$$
f(r) \propto r^{-s}, \qquad s \approx 1 .
$$

A handful of function words make up a large share of all tokens, and a long tail of words appears once (hapax legomena).

**Heaps' law** says the number of distinct words grows sublinearly but without bound in the number of tokens $n$:

$$
V(n) = K n^{\beta}, \qquad 0.4 \lesssim \beta \lesssim 0.8 .
$$

The data-science consequence: no matter how much text you train on, new text brings new words (names, typos, slang, product codes).
A word-level vocabulary must either grow forever or map unseen words to a single `<unk>` token and lose them.

### Subword tokenization and BPE

Subword tokenizers keep a fixed vocabulary in which frequent words are single tokens and rare words decompose into frequent fragments, falling back to characters or bytes.
Nothing is ever OOV.

Byte-pair encoding (BPE), adapted to NLP by Sennrich et al. (2016), learns the vocabulary greedily:

1. Split every training word into characters plus an end-of-word marker.
2. Count adjacent symbol pairs, weighted by word frequency.
3. Merge the most frequent pair into a new symbol and record the merge.
4. Repeat for a chosen number of merges; the vocabulary size is the alphabet plus the number of merges.

To encode a new word, apply the learned merges in the order they were learned.
WordPiece (BERT) picks merges by likelihood gain rather than raw count, and Unigram (SentencePiece, T5) starts from a large vocabulary and prunes it; byte-level BPE (GPT-2 onward) uses the 256 byte values as the alphabet so any input is encodable.

> [!info] Covered in depth elsewhere
> The hand-traced BPE walkthrough, WordPiece and Unigram objectives, vocabulary-size trade-offs for LLMs and token economics live in [TDE Volume 01 Chapter 03 Tokenization](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_03_Tokenization.md).
> This note adds the corpus measurements a data scientist needs: fertility, OOV rate and what tokenization does to features.

**Fertility** (tokens per word) is the practical summary of a subword tokenizer on your data.
It drives sequence length, so it drives cost and the effective context length of a transformer; a domain with high fertility (code, chemistry, non-English text under an English tokenizer) is a domain the tokenizer was not built for.

### Stemming and lemmatization

Both map inflected forms to a shared key so a sparse model pools their evidence.

| | Stemming | Lemmatization |
| :--- | :--- | :--- |
| Method | Suffix-stripping rules (Porter 1980, Snowball) | Dictionary lookup plus part-of-speech |
| Output | A stem, often not a word ("studi") | A dictionary form ("study") |
| "ran" | Unchanged | "run" (needs to know it is a verb) |
| Speed | Very fast | Slower, needs a tagger |
| Failure | Over-stemming merges unrelated words; under-stemming splits related ones | Wrong part-of-speech gives the wrong lemma |

Use them for small-data sparse models and for search recall.
Do not use them with transformers: the subword tokenizer already shares pieces across inflections, and the model uses the inflection.

Not executed here: nltk and spaCy are not installed in this repo's environment, so this snippet only shows the API.

```python
from nltk.stem import PorterStemmer, WordNetLemmatizer

PorterStemmer().stem("studies")  # 'studi'
WordNetLemmatizer().lemmatize("ran", pos="v")  # 'run'

import spacy

nlp = spacy.load("en_core_web_sm")
[(t.text, t.lemma_, t.pos_) for t in nlp("The mice were running")]
```

### Stop words

Stop words are frequent function words ("the", "of", "is").
Removing them shrinks sparse matrices and can help topic models and keyword search.
But stock stop lists are aggressive: scikit-learn's English list has 318 words and includes "not", "no", "never", "nor", "against" and "without".
For sentiment, intent, negation-sensitive classification and anything fed to a transformer, keep them.

> [!tip] Intuition
> Preprocessing is feature selection done before you have looked at the label.
> Every token you merge or drop is a hypothesis that it does not matter for the target; test that hypothesis like any other.

## Worked examples

All numbers below are computed in [code/text_preprocessing_and_tokenization.py](code/text_preprocessing_and_tokenization.py).
The corpus is 1,000 English movie plot summaries from the archive's clustering lab.

### Example 1: two "cafe"s that are not equal

The string "cafe" with a precomposed accent has length 4; with a combining accent it has length 5.
They render identically and compare unequal; after NFC normalization they compare equal.
NFKC additionally folds the "fi" ligature and full-width digits, so a ligature-plus-full-width string becomes exactly "file 2026".
Stripping accents (NFD, then drop combining marks) turns "naive resume" with diacritics into plain ASCII.

### Example 2: three tokenizers, one sentence

The sentence is `Dr. O'Neil didn't pay $12.50 for the e-mail service, did she?`.

| Tokenizer | Tokens | What goes wrong or right |
| :--- | :--- | :--- |
| `str.split()` | 11 | Punctuation glued on: "service,", "she?" |
| Letters only, `[A-Za-z]+` | 13 | "didn" and "t", "O" and "Neil", "e" and "mail"; the price disappears |
| Rule-based regex | 13 | Keeps "Dr.", "O'Neil", "didn't", "$12.50", "e-mail"; splits "," and "?" off as tokens |

The letters-only and rule-based tokenizers produce the same count but share only 6 of their 13 tokens ("pay", "for", "the", "service", "did", "she"), which is why "number of tokens" is not a check that a tokenizer works.

### Example 3: Zipf and Heaps on 428,000 words of movie plots

Lowercased letter-only tokenization gives 427,995 tokens and 24,413 distinct words.

- The ten most frequent words ("the", "to", "and", "a", "of", ...) are 24.6 percent of all tokens.
- 37.9 percent of distinct words appear exactly once.
- scikit-learn stop words are 47.2 percent of all tokens.
- The log-frequency against log-rank slope over ranks 10 to 1,000 is about -0.91, close to Zipf's -1.
- Fitting $V(n) = K n^\beta$ on growing prefixes gives $\beta \approx 0.65$, so the fitted law predicts $2^{0.65} \approx 1.57$, about 57 percent more distinct words each time the corpus doubles.
  The actual growth from half the corpus to all of it is only 39 percent, a local exponent $\log_2(V(n)/V(n/2))$ of 0.48: the log-log curve flattens at large $n$, and a single power law fitted over all prefix sizes overstates growth at the top.

### Example 4: BPE from scratch, and why it beats a word vocabulary on new text

The implementation reproduces the classic toy trace (corpus "low" 5, "lower" 2, "newest" 6, "widest" 3): the first five merges are (e, s), (es, t), (est, _), (l, o), (lo, w), and the unseen word "lowest" encodes as "low" + "est_".

Trained on the word frequencies of the first 800 plots and evaluated on the other 200:

| Merges | Held-out pieces per word |
| ---: | ---: |
| 0 (characters plus end marker) | 5.54 |
| 300 | 2.38 |
| 1,000 | 1.83 |
| 3,000 | 1.45 |

A word vocabulary of the same size (the 3,027 most frequent training words) leaves 19.0 percent of held-out tokens OOV, covering 7,516 distinct out-of-vocabulary word types, while BPE leaves none.
With 3,000 merges, "unbelievably" encodes as "un" + "believ" + "ably_", a sensible morphology, while "spaceships" becomes "sp" + "ac" + "es" + "hi" + "ps_": a frequency accident, because "space" was not frequent enough in movie plots to earn a merge.
Real tokenizers are full of such accidents, which is why fertility on your domain is worth measuring before you trust a tokenizer.

### Example 5: what a stemmer does to the vocabulary

A deliberately crude suffix stripper (not Porter) reduces 24,413 word types to 19,350, a 20.7 percent reduction.
It over-stems ("news" and "new" both become "new") and under-stems ("running" becomes "runn" while "run" stays "run"; irregular "ran" is untouched).
Porter fixes the double consonant case with extra rules; only a lemmatizer with part-of-speech maps "ran" to "run".

### Example 6: stop-word removal destroys a sentiment signal

On 2,000 short reviews where negation flips the label ("the plot was not good" is negative), a logistic regression on unigrams and bigrams scores 5-fold accuracy above 0.99.
Adding `stop_words="english"` to the same `CountVectorizer` deletes "not" and "never" and the accuracy falls to about 0.54, barely above a coin flip.

## Pitfalls

- **Different preprocessing at training and serving time.**
  Put normalization and tokenization in one function or a fitted pipeline object, and test that it gives identical tokens in both environments.
- **Removing stop words by default.**
  Check the stop list for negations and task words, and compare validation scores with and without removal.
- **Lowercasing or stemming text for a pretrained transformer.**
  Feed raw (normalized) text to the model's own tokenizer; a cased model needs the case.
- **Trusting a tokenizer outside its domain.**
  Measure fertility and inspect segmentations of frequent domain terms; consider domain-adaptive tokenization or a domain model if fertility is high.
- **Fitting the vocabulary on all data before splitting.**
  The vocabulary and document frequencies are fitted statistics; fit them on training folds only, or rare test-only words leak into features (see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
- **Silently mapping OOV words to nothing.**
  Track the OOV rate on fresh data as a monitoring metric; a rising rate is an early drift signal.
- **Counting characters as tokens for cost or context budgeting.**
  Token counts depend on the tokenizer and language; count with the actual tokenizer.

## Flashcards

#flashcards/ds/nlp

What is the difference between NFC and NFKC normalization?
?
NFC composes canonically equivalent sequences (base plus combining accent into one code point).
NFKC also folds compatibility characters such as ligatures, full-width forms and superscripts, which is lossy but good for search.

Why does a word-level vocabulary always leave OOV words on new text?
?
Heaps' law: the number of distinct words keeps growing as about $n^\beta$ with corpus size, so new text keeps bringing unseen names, typos and rare words.

How does BPE training work in one sentence?
?
Start from characters, repeatedly merge the most frequent adjacent symbol pair into a new symbol, and stop after a chosen number of merges.

How is a new word encoded with a trained BPE model?
?
Split it into characters plus the end marker and apply the learned merges in the order they were learned.

What is tokenizer fertility and why care?
?
Average tokens per word on your text.
It sets sequence length and therefore cost and effective context, and high fertility flags a domain the tokenizer was not built for.

Stemming versus lemmatization?
?
Stemming strips suffixes by rule and may produce non-words; lemmatization maps to the dictionary form using a lexicon and part of speech, so it handles "ran" to "run".

When must you not remove stop words?
?
When function words carry the label: sentiment and negation, intent, question detection, and whenever the input goes to a transformer.

Why should you not lowercase text before a cased pretrained model?
?
The model was trained on cased text with a cased tokenizer; lowercasing changes the tokenization and removes signal such as proper nouns.

What does Zipf's law say about a corpus?
?
Word frequency falls roughly as one over rank, so a few function words dominate token counts and most distinct words are rare.

## Connections

- Before this: [Text Cleaning and Regular Expressions](../04-Data-Acquisition-and-Wrangling/08-Text-Cleaning-and-Regular-Expressions.md).
- Next: [Bag of Words, TF-IDF and Text Classification](02-Bag-of-Words-TF-IDF-and-Text-Classification.md) turns tokens into features; [Transformer Models for NLP](06-Transformer-Models-for-NLP.md) uses pretrained subword tokenizers.
- Information theory link: perplexity and cross-entropy per token depend on the tokenizer; see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
- In The-Distinguished-Engineer: [Tokenization](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_03_Tokenization.md) for WordPiece, Unigram, byte-level BPE and LLM token economics.
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) for dictionary tone measures, where tokenization choices change the signal.
- Labs: [NLP cheat sheet and tokenizers notebooks](../90-Archive/12-NLP/NLP) (spaCy and NLTK tokenization, stemming, lemmatization, stop words).

## Further reading

- Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft, free online), the chapter on words, tokenization, normalization and BPE; chapter numbers change between drafts.
- Manning, Raghavan and Schutze, *Introduction to Information Retrieval*, chapter 2 (tokenization, stemming, stop words) and chapter 5 (Zipf and Heaps).
- Sennrich, Haddow and Birch, "Neural Machine Translation of Rare Words with Subword Units", ACL 2016: the BPE paper.
- Kudo and Richardson, "SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing", EMNLP 2018.
- Porter, "An algorithm for suffix stripping", *Program* 14(3), 1980.
- [Unicode Standard Annex 15: Unicode Normalization Forms](https://unicode.org/reports/tr15/).
- [Hugging Face tokenizers documentation: tokenization algorithms](https://huggingface.co/docs/tokenizers/index).
