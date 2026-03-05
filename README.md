# ConceptAxes: Latent Space Interpretation via In-the-Loop Fine-Tuning

**MIT MEng Thesis** | Collin Wen | EECS, May 2025
**Advisor:** Andrew B. Lippman — MIT Media Lab, Viral Communications Group

---

## Overview

This repository contains the full research codebase for the MEng thesis *"Methods for Latent Space Interpretation via In-the-loop Fine-Tuning."*

Embedding models convert text into high-dimensional vectors that encode semantic similarity — but these vectors are opaque by default. The central question this work addresses: **can we force specific human-interpretable concepts to align directly with embedding dimensions?**

The answer is **ConceptAxes**: a pipeline that takes user-defined concepts (e.g., *realism/abstraction*, *revenue growth*), uses LLM augmentation to label a dataset, and fine-tunes an embedding model so that its output dimensions encode those concepts directly. The result is a latent space that is both visualizable and interpretable in terms that matter to the user.

This approach was validated across two domains:
- **Fine Arts** — Met Museum artwork descriptions labeled on axes of *realism*, *spirituality*, and *traditionalism*
- **Financial Risk** — Public company 10-Q earnings transcripts labeled across 10 financial risk dimensions, correlated with stock beta

---

## Thesis Abstract

> With language models increasing exponentially in scale, being able to interpret and justify model outputs is an area of increasing interest. Leveraging fine-tuning mechanisms, dimension reduction algorithms and Sparse Autoencoders (SAEs), this work surveys state-of-the-art techniques to visualize the latent space in highly interpretable dimensions. ConceptAxes, derived from these techniques, is a framework to produce axes that can capture high-level ideas that are ingrained into embedding models. ConceptAxes with highly interpretable dimensions allow for better justification for the latent space and clusters. This method of increasing embedding transparency proves valuable in various domains: (1) AI-enhanced creative exploration can be more guided and customized for a particular experience and (2) high-level insights can be made more intuitive with vast text datasets.

---

## Repository Structure

```
LatentSpaceExploration/
│
├── README.md
│
├── 📁 experiments-pt1/           # Phase 1: Preliminary experiments
│   ├── LatentLabProject.ipynb    #   Quote nudging & embedding nudging
│   ├── ArtworkEmbeddings.ipynb   #   Concept mapping on Met Museum art
│   ├── RiskEmbeddings.ipynb      #   Risk embedding analysis on 10-Q transcripts
│   └── FeatureAxesAnalysis.ipynb #   Feature axis extraction and analysis
│
├── SAEPipeline1.ipynb            # Phase 2: SAE experiments (political discourse)
├── SAEPipeline2.ipynb            # Phase 2: Extended SAE pipeline (multi-dataset)
│
├── DataAugmentation.ipynb        # Phase 3: LLM-based dataset labeling pipeline
├── EmbeddingFinetuning.ipynb     # Phase 3: DRL fine-tuning for ConceptAxes
│
└── 📁 EmbedFT/                   # Phase 4: Interactive visualization apps
    ├── FineArtsVis/              #   Dash app — Met Museum artwork explorer
    └── RiskVis/                  #   Dash app — Financial transcript risk explorer
```

> **Note:** All datasets are accessed via Google Drive through Colab integration and are not included in this repository. See [Dataset References](#dataset-references) for sources.

---

## Experimental Pipeline

The research progressed through four phases, each building on the last.

```
Phase 1: Preliminary Experiments
    └─ Explore natural concept encoding in embeddings
    └─ Test embedding nudging (contrastive fine-tuning)
    └─ SAE feature extraction experiments
         │
         ▼
Phase 2: Sparse Autoencoder Research
    └─ Train SAEs on transformer layer activations
    └─ Extract sparse features from political/domain text
         │
         ▼
Phase 3: ConceptAxes Pipeline  ← Core Contribution
    └─ LLM augmentation → ground truth labels
    └─ RAG-score chunking for long documents
    └─ DRL fine-tuning with LoRA on Nomic Embed
         │
         ▼
Phase 4: Visualization & Evaluation
    └─ Interactive Dash web apps
    └─ UMAP / PCA / direct-dimension views
    └─ Pearson correlation & K-Means evaluation metrics
```

---

## Phase 1: Preliminary Experiments (`experiments-pt1/`)

These notebooks establish feasibility and explore the natural structure of embedding models before introducing fine-tuning.

### `LatentLabProject.ipynb` — Embedding Nudging with Quotes

The first experiment tests whether fine-tuning can bring quote embeddings closer to their topic tags (e.g., *inspirational*, *love*, *religion*) using a custom pairwise contrastive loss:

```
L = α·L_similarity + β·L_unrelated + γ·L_spread + δ·L_center
```

- **Dataset:** GoodReads quotes (`Abirate/english_quotes`, ~2,500 quotes, 47 tags)
- **Model:** Nomic Embed Text 1.5 (768-dim)
- **Result:** Distance-to-centroid (DTC) improved from **15.79 → 3.07** after fine-tuning, demonstrating that contrastive loss can significantly rearrange concept space
- **Key finding:** Embedding nudging works but struggles with multi-tag overlaps — motivates the move to explicit disentangled features in Phase 3

### `ArtworkEmbeddings.ipynb` — Fine Arts Concept Mapping

Explores natural concept encoding in artwork descriptions from the Met Museum. Tests multi-axis concept learning (realism/abstract, spiritual/secular, traditional/innovative) with image-based visualization and interactive exploration of the latent dimensions.

### `RiskEmbeddings.ipynb` — Financial Risk Embedding Analysis

Initial exploration of 10-Q financial transcripts. Tests whether risk scores assigned by Gemini 2.0 are reflected in raw embedding space using UMAP visualization. Connects company embeddings to stock beta values for external validation.

- **Key finding:** Embeddings of full transcripts produce noisy risk mappings; embeddings of LLM-generated summaries produce a clear linear pattern — evidence that superimposed concepts interfere with direct visualization

### `FeatureAxesAnalysis.ipynb` — Feature Axis Analysis

Comprehensive analysis of learned feature dimensions across datasets. Applies PCA, UMAP, and t-SNE with supervised labels, analyzes orthogonality of learned axes, and computes correlations between embedding dimensions and financial metrics (stock beta).

---

## Phase 2: Sparse Autoencoder Experiments

These notebooks explore mechanistic interpretability techniques, training SAEs on transformer layer activations to extract sparse, monosemantic features — inspired by Bricken et al. and Anthropic's work on dictionary learning.

### `SAEPipeline1.ipynb` — SAE on Political Discourse

- **Base model:** Nomic Embed Text 1.5, hooks into encoder layers 8–9 (768-dim activations)
- **SAE architecture:** 768 → 2048 hidden dims (4× expansion), 5% sparsity target
- **Loss:** MSE reconstruction + KL divergence sparsity penalty + L1 regularization
- **Datasets:**
  - Political Tweets (`Jacobvs/PoliticalTweets`)
  - MIT Media Lab Projects (custom JSON)
  - Wine Magazine reviews (`GroNLP/ik-nlp-22_winemag`)
- **Output:** Interactive Plotly visualization mapping sparse features to political sentiment dimensions
- Compares "pragmatic" vs. "idealistic" language feature activations

### `SAEPipeline2.ipynb` — Extended SAE Pipeline

- Multi-layer analysis: extracts activations from layers 7–11 simultaneously
- Adds political articles dataset (`valurank/PoliticalBias_AllSides_Txt`)
- Exports activation matrices as `.npy` files for downstream analysis
- More robust batch processing with error handling and larger dataset support (~190K political tweets)

---

## Phase 3: ConceptAxes Pipeline (Core Contribution)

The main contribution of the thesis. These two notebooks implement the full end-to-end system for creating concept-aligned embeddings.

### System Design

```
User-defined features
    { "Revenue Growth":  "measures consistency of top-line growth..." }
    { "Realism/Abstract": "realistic artwork shows real-life scenes..." }
         │
         ▼
LLM Augmentation  (Gemini Flash 2.0)
    └─ Assigns feature values [-1.0, 1.0] per document chunk
    └─ Computes RAGSCORE = cosine_sim(chunk_embed, feature_description_embed)
         │
         ▼
Chunk Aggregation
    └─ Mask out low-relevance chunks per feature  (threshold τ = 0.5)
    └─ Weighted sum:  E = Σ RAGSCORE_i,j · chunk_embed_i,j
         │
         ▼
DRL Fine-Tuning  (LoRA on Nomic Embed, rank=16)
    └─ MSE loss: predicted embedding dims vs. LLM-assigned feature values
    └─ Per-feature mask — only relevant chunks contribute gradient
         │
         ▼
ConceptAxes Embedding Model
    └─ First N dims directly encode user-defined concepts
    └─ Remaining dims preserve topic-based similarity via contrastive loss
```

### `DataAugmentation.ipynb` — LLM-Based Dataset Labeling

Builds the labeled training dataset for the financial risk domain.

- **Input:** ~475 public company 10-Q earnings transcripts (~9,501 chunks of 512 tokens)
- **LLM APIs:** Google Gemini 2.0 Flash, OpenAI GPT-4o, Deepseek (with API key rotation and rate limit handling)
- **Output:** Augmented dataset with per-chunk LLM labels and RAGSCORE relevance weights

**10 Financial Risk Features** (each scored −1.0 to +1.0):

| Feature | What it measures |
|---|---|
| Revenue Growth | Consistency and acceleration of top-line growth |
| Profitability Efficiency | Margin metrics, pricing power, cost control |
| Financial Sustainability | Cash flow, debt levels, EBITDA, liquidity |
| Management Reliability | Leadership quality, governance, board alignment |
| Competitive Strength | Brand defensibility, IP, market share |
| Operation Resilience | Supply chain, input costs, capacity shock exposure |
| Regulatory Risk | Litigation exposure and legal issues |
| Macro Sensitivity | Interest rates, inflation, FX, commodity exposure |
| Customer Base | Customer concentration and diversification |
| Growth Opportunities | R&D, new markets, product development pipeline |

### `EmbeddingFinetuning.ipynb` — Disentangled Representation Learning

Fine-tunes the embedding model so that concept dimensions directly encode the labeled features.

- **Base model:** Nomic Embed Text 1.5 (768-dim)
- **Fine-tuning method:** LoRA (rank=16) via PEFT — efficient gradient computation
- **Training objective:** Dimension-wise DRL (Wang et al., 2024)
  - MSE loss between predicted embedding values and LLM-assigned feature labels
  - RAGSCORE mask applied per feature per chunk — irrelevant chunks contribute zero gradient
- **Two modes implemented:**
  1. **Pairwise Contrastive Learning (PCL):** For categorical/tag-based data
  2. **Disentangled Representation Learning (DRL):** For continuous feature data
- **Training:** 50 epochs (financial domain), 20 epochs (arts domain), batch size 128
- **Split:** 5,700 train / 3,801 validation (financial transcripts)

---

## Phase 4: Interactive Visualizations (`EmbedFT/`)

Web applications for exploring the trained ConceptAxes embeddings interactively. Built with Dash (Plotly) and Bootstrap.

### `EmbedFT/FineArtsVis/` — Fine Arts Explorer

An interactive gallery for exploring Met Museum artwork through the lens of three learned concept axes.

**Key files:**
- `app.py` — Main Dash application
- `config.json` — Dataset config (feature names, embedding size, metadata columns)
- `image_cache.py` — Manages base64-encoded artwork image cache
- `data/ArtworkImages.json` — Precomputed image cache
- `generate_images.ipynb` — Downloads and preprocesses artwork images
- `requirements.txt` — Python dependencies

**Visualization modes:**
| Mode | Description |
|---|---|
| Direct Dimensions | X/Y axes map directly to concept embedding dimensions |
| Concept Axes (PCA) | PCA-reduced view of the learned feature subspace |
| Remaining Dimensions | UMAP on non-concept dims to show topic clusters |

**Learned concept dimensions:**
| Dim | Concept Axis |
|---|---|
| 0 | Realism ↔ Abstract |
| 1 | Spiritual ↔ Secular |
| 2 | Traditional ↔ Innovative |

**Running locally:**
```bash
cd EmbedFT/FineArtsVis
pip install -r requirements.txt
python app.py
```

### `EmbedFT/RiskVis/` — Financial Risk Explorer

Visualizes 10-Q transcript embeddings across 10 financial risk dimensions with stock beta overlay.

**Key files:**
- `RiskVisualization.ipynb` — Main visualization notebook
- `FetchInfo.py` — Financial data utilities:
  - `compute_quarterly_beta()` — Fetches quarterly returns via yfinance, computes β = cov(stock, S&P500) / var(S&P500)
  - `fetch_company_icon()` — Retrieves and resizes company logos via Clearbit API
- `data/CompanyIcons.json` — Precomputed company logo cache
- `Results/plot_losses.ipynb` — Training loss visualization
- `Results/convert_results.py` — Converts and saves model outputs

**Interface features:**
- Select any two of 10 concept dimensions as X/Y axes
- Color points by beta (market volatility) or categorical metadata
- Year filter to contextualize transcripts by reporting period
- Click a point to see the highest-RAGSCORE transcript chunks contributing to each feature score

---

## Evaluation & Results

Two quantitative metrics assess how well fine-tuned embeddings encode the labeled concepts:

**1. Pearson Correlation** (`compute_correlation` in `EmbedFT/Results/`)
Samples 10,000 random document pairs and measures whether embedding distance correlates with feature value difference. Higher = better concept encoding.

**2. K-Means Neighborhood MSE** (`kmeans_evaluate`)
For each document, finds k=25 nearest neighbors in embedding space and compares their average feature value to the true value. Lower MSE = similar-valued items cluster together.

**Results on Met Museum Fine Arts dataset:**

| Feature | Correlation (pre-FT) | Correlation (post-FT) | Δ |
|---|---|---|---|
| Realism | 0.1694 | 0.4910 | **+0.32** |
| Spiritual | 0.1724 | 0.4900 | **+0.32** |
| Traditional | 0.1732 | 0.4833 | **+0.31** |
| **Average** | **0.1717** | **0.4881** | **+0.32** |

K-Means MSE improved from **0.0711 → 0.0366** on average across all three features, indicating significantly better clustering of similarly-valued artworks after fine-tuning.

---

## Key Technologies

| Category | Tools |
|---|---|
| Embedding model | `nomic-ai/nomic-embed-text-v1` (Nomic Embed Text 1.5, 768-dim) |
| Fine-tuning | PyTorch, HuggingFace Transformers, PEFT (LoRA) |
| Sparse Autoencoders | Custom PyTorch SAE with dictionary learning |
| Dimensionality reduction | UMAP, PCA, t-SNE |
| LLM augmentation | Google Gemini 2.0 Flash, OpenAI GPT-4o, Deepseek |
| Data | Pandas, NumPy, LangChain (chunking), HuggingFace Datasets |
| Visualization | Plotly, Dash, Dash Bootstrap Components, Matplotlib |
| Financial data | yfinance (beta), Clearbit API (company logos) |

---

## Dataset References

| Dataset | Source | Used in |
|---|---|---|
| GoodReads Quotes | [`Abirate/english_quotes`](https://huggingface.co/datasets/Abirate/english_quotes) | Phase 1: Quote nudging |
| Political Tweets | `Jacobvs/PoliticalTweets` (HuggingFace) | Phase 2: SAE |
| Political Articles | `valurank/PoliticalBias_AllSides_Txt` | Phase 2: SAE |
| Wine Reviews | `GroNLP/ik-nlp-22_winemag` | Phase 2: SAE |
| 10-Q Transcripts | Motley Fool (~475 transcripts, private CSV) | Phase 3–4: Financial |
| Met Museum Fine Arts | [Kaggle](https://www.kaggle.com/datasets/abdelrahmanekhaldi/the-metmeuseum-fine-arts-collection) | Phase 1, 3–4: Arts |
| MIT Media Lab Projects | Internal JSON | Phase 1–2 |

---

## Related Work

| Work | Relevance |
|---|---|
| Bricken et al. — *Towards Monosemanticity* (Anthropic, 2023) | SAE dictionary learning for feature extraction |
| Wang et al. — *Disentangled Representation Learning* (2024) | DRL framework adapted for embedding fine-tuning |
| Dunnell et al. — *Latent Lab* (MIT Media Lab, 2023) | Platform this work aims to extend with ConceptAxes |
| Nussbaum et al. — *Nomic Embed* (2024) | Base embedding model used throughout |
| Nomic Atlas | Embedding visualization platform, semantic axes inspiration |

---

## Thesis

The full thesis document is available at [`MEng_Thesis.pdf`](MEng_Thesis.pdf).

```
Collin Wen. "Methods for Latent Space Interpretation via In-the-loop Fine-Tuning."
MEng Thesis, MIT EECS, May 2025.
Advisor: Andrew B. Lippman, MIT Media Lab, Viral Communications Group.
```
