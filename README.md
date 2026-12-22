<div align="center">
<h1>Multilingual-SAE: Cross-Linguistic Activation Gaps in Gemma-2-2B</h1>

<a href="https://richmondsin.github.io/Multilingual-SAE/"><img src="assets/multilingual_sae_cover.gif" alt="Ten languages compared: their embeddings look alike, their SAE activations and accuracy differ widely, and fine-tuning raises the activations" width="100%"></a>
</div>

<div align="center">
<h2>Uncovering Cross-Linguistic Disparities in LLMs using Sparse Autoencoders</h2>
</div>
<div align="center">

[Richmond Sin Jing Xuan](https://richmondsin.github.io/),
Jalil Huseynov,
Yang Zhang

National University of Singapore

[![Website](https://img.shields.io/badge/Website-Multilingual--SAE-blue)](https://richmondsin.github.io/Multilingual-SAE/)
[![arXiv](https://img.shields.io/badge/arXiv-2507.18918-b31b1b)](https://arxiv.org/abs/2507.18918)
[![Paper page](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2507.18918)

</div>

This repository contains the code of **Uncovering Cross-Linguistic Disparities in LLMs using Sparse Autoencoders**.

Multilingual LLMs generalize well across languages, but medium-to-low resource languages still score lower on common
benchmarks. We use Sparse Autoencoders (SAEs) from Gemma Scope to compare how strongly Gemma-2-2B activates for 10 languages,
across all 26 residual layers. Languages can look similar in embedding space while their SAE features respond much more
weakly. We then fine-tune with LoRA to bring these activations closer to those of English. The project page is
[richmondsin.github.io/Multilingual-SAE](https://richmondsin.github.io/Multilingual-SAE/).

## ✨ Highlights

- 🔍 **Similar embeddings, different activations**: most languages stay above 0.8 cosine similarity to English in the
  intermediate layers, but their benchmark scores differ widely.
- 📉 **A gap in every layer**: medium-to-low resource languages have lower SAE activations in all 26 layers. The gap peaks at
  26.27% in layer 6 and is still 19.89% in layer 25.
- 🔗 **The gap tracks performance**: the activation difference with English correlates with benchmark accuracy
  (Pearson's r from -0.93 to -0.95).
- 🎯 **Activation-aware fine-tuning**: at layer 20, activations rise by 93.87% for Marathi, 87.69% for Malayalam and 86.32% for
  Hindi, while English keeps at least 90% of its original activation.
- ⚖️ **Alignment is not sufficient alone**: for Malayalam, ARC-Challenge improves by 1.44 points, but MMLU and HellaSwag drop.

## 🌍 Languages

| Group | Languages |
|---|---|
| High-resource | English (en, the reference), Chinese (zh), Russian (ru), Spanish (es), Italian (it) |
| Medium-to-low resource | Indonesian (id), Catalan (ca), Marathi (mr), Malayalam (ml), Hindi (hi) |

## 🧠 Method

- **The data**: we take English phrases from [Neuronpedia](https://www.neuronpedia.org/) that reach at least 80% of a feature's
  highest activation, keep a window of 3 tokens on each side of the most activated token, and translate them into nine
  languages with Helsinki-NLP models. This gives about six million phrases.
- **Embedding similarity**: the cosine similarity between the mean-pooled residual activations of each English phrase and its
  translations, for each layer.
- **SAE activations**: the mean activation of each SAE feature in each language, and the percentage gap between the two
  language groups in each layer.
- **Fine-tuning**: LoRA with an activation alignment loss. One term pulls the target language's activation toward the English
  one. The other, weighted by α, keeps English close to its original activation.

The main fine-tuning run uses 4,000 samples from all nine non-English languages, α = 1.00, 2 iterations, target layer 20 and
LoRA on layers 0 to 20.

## 📊 Results

### Embedding similarity to English

<p align="center"><img src="assets/embedding_similarity.png" alt="Cosine similarity between English and nine other languages across the 26 layers of Gemma-2-2B" width="80%"></p>

### Activation gap between the language groups

<p align="center"><img src="assets/activation_gap.png" alt="Activation difference between high-resource and medium-to-low resource languages in each layer" width="80%"></p>

### Benchmark accuracy of Gemma-2-2B (%)

| Language | ARC-Challenge | HellaSwag | MMLU |
|---|---|---|---|
| English | 53.67 | 76.23 | 49.15 |
| Chinese | 42.22 | 54.98 | 40.71 |
| Russian | 37.90 | 54.54 | 40.22 |
| Spanish | 45.07 | 62.95 | 44.57 |
| Italian | 43.91 | 57.72 | 43.70 |
| Indonesian | 40.14 | 55.92 | 42.30 |
| Catalan | 38.71 | 50.24 | 42.16 |
| Marathi | 26.16 | 30.99 | 31.54 |
| Malayalam | 26.34 | 29.44 | 29.05 |
| Hindi | 30.47 | 39.77 | 35.85 |

<details>
<summary>The same results as a figure</summary>

<p align="center"><img src="assets/benchmark_accuracy.png" alt="Benchmark accuracy of each language on ARC-Challenge, HellaSwag and MMLU" width="80%"></p>

</details>

### After fine-tuning (layer 20)

<p align="center"><img src="assets/finetuning_gains.png" alt="Activation improvement and English activation retention for each language after fine-tuning" width="80%"></p>

| Malayalam accuracy (%) | Original | Fine-tuned |
|---|---|---|
| ARC-Challenge | 26.34 | 27.77 |
| MMLU | 29.05 | 25.10 |
| HellaSwag | 29.44 | 27.03 |

## 🛠️ Installation

### Requirements

- NVIDIA GPUs. We used one workstation with four RTX A6000 GPUs, so most steps come as four scripts, one for each GPU.
- `tmux` for the `run_*.sh` launchers.
- Access to [Gemma-2-2B](https://huggingface.co/google/gemma-2-2b) and [Gemma Scope](https://huggingface.co/google/gemma-scope-2b-pt-res)
  on Hugging Face.

### Install

```bash
git clone https://github.com/richmondsin/Multilingual-SAE.git && cd Multilingual-SAE
pip install -r requirements.txt
# also used by the code, but not pinned in requirements.txt
pip install peft lm_eval
```

## 🧑‍💻 Usage

The folders are numbered in the order of the pipeline, and so are the files inside them. The scripts read and write files in
the folder they run from, so place the model and the output of the previous step there first. Settings such as `target_layer`
and `layer_to_process` are set inside each script.

| Step | Folder | Main files |
|---|---|---|
| Download the model and SAEs, clean and translate the phrases | `01 Data Preparation & Preprocessing` | `1_gemma_download.ipynb`, `2_gemma_cleaning_*.py`, `4_gemma_translate.py` |
| Calculate and analyze the base activations | `02 Baseline Activation Calculation & Analysis` | `5_gemma_calculate_*_base_4k.py`, `6_gemma_ratio.ipynb`, `7_gemma_analysis.ipynb` |
| Prepare the benchmark data | `03 Baseline Benchmark Evaluations` | `9_*.ipynb`, `10_*.ipynb`, `11_*.ipynb` |
| Compare the residual activations | `04 Residual Activation Calculations & Analysis` | `residual_layer_similarity_testing.ipynb` |
| Fine-tune the model | `05 Fine-tuning LLM` | `13_gemma_finetune_4k_*.py`, `13_gemma_finetune_16k_*.py` |
| Test the base and fine-tuned models | `06 Fine-tuned Benchmark Evaluations` | `14_gemma_evaluation_base_*.py`, `14_gemma_evaluation_finetuned_*.py` |
| Calculate and analyze the fine-tuned activations | `07 Fine-tuned Activation Calculation & Analysis` | `15_gemma_calculate_*_finetuned_*.py`, `16_*.ipynb`, `17_*.ipynb` |

`4k` files use the first 4,000 SAE features of a layer, and `16k` files use all 16,384.

### Calculate the activations

```bash
cd "02 Baseline Activation Calculation & Analysis"
# GPU 0; scripts 2 to 4 are for the other GPUs
bash run_gemma_in_tmux_1_base_4k.sh
```

### Fine-tune

```bash
cd "05 Fine-tuning LLM"
bash run_gemma_finetune_4k_in_tmux_1.sh
```

### Test a model

The evaluation launchers read `HF_TOKEN` from a `.env` file in the same folder. Keep that file out of git.

```bash
cd "06 Fine-tuned Benchmark Evaluations"
bash run_gemma_finetuned_eval_in_tmux_1.sh
```

> [!WARNING]
> The evaluation scripts upload their results and samples to a **public** Hugging Face repository
> (`push_results_to_hub=True`, `public_repo=True`). Change `--hf_hub_log_args` first if you do not want this.

## 📁 Repository layout

```text
01 Data Preparation & Preprocessing/               download, cleaning, context windows, translation
02 Baseline Activation Calculation & Analysis/     SAE activations of the base model, ratios and plots
03 Baseline Benchmark Evaluations/                 ARC-Challenge, HellaSwag, MMLU and TruthfulQA data
04 Residual Activation Calculations & Analysis/    cosine similarity of the residual activations, with results
05 Fine-tuning LLM/                                training data and LoRA fine-tuning
06 Fine-tuned Benchmark Evaluations/               tests of the base and fine-tuned models
07 Fine-tuned Activation Calculation & Analysis/   SAE activations of the fine-tuned model, ratios and plots
assets/                                            the figures of this README
docs/                                              the project page
requirements.txt                                   Python packages
tasks_list.txt                                     the tasks of lm-evaluation-harness
```

Files with `.5` in their number, such as `2.5_gemma_data_check.ipynb`, are mostly checks of the previous step's output. This
is a snapshot of the project code, published without its original commit history.

## 📝 Citation

```bibtex
@misc{sin2025uncovering,
  title  = {Uncovering Cross-Linguistic Disparities in LLMs using Sparse Autoencoders},
  author = {{Richmond Sin Jing Xuan} and Jalil Huseynov and Yang Zhang},
  year   = {2025},
  eprint = {2507.18918},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url    = {https://arxiv.org/abs/2507.18918}
}
```

## 🙏 Acknowledgements

We build on [Gemma-2-2B](https://huggingface.co/google/gemma-2-2b),
[Gemma Scope](https://huggingface.co/google/gemma-scope-2b-pt-res), [Neuronpedia](https://www.neuronpedia.org/), the
[Helsinki-NLP](https://huggingface.co/Helsinki-NLP) translation models, [Okapi](https://github.com/nlp-uoregon/Okapi) and
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
