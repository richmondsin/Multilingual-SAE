# SAE Language Bias: Analyzing Multilingual Activation Disparities in Gemma-2-2B

Code for the paper [Uncovering Cross-Linguistic Disparities in LLMs using Sparse Autoencoders](https://arxiv.org/abs/2507.18918).

**Authors:** Richmond Sin Jing Xuan, Jalil Huseynov, Yang Zhang

This is a snapshot of the project code, published without its original commit history.

## Overview

This repository investigates language bias in feature space using Sparse Autoencoders (SAEs) applied to Gemma-2-2B via Gemma Scope. The study explores how activation disparities emerge across 10 languages, their correlation with multilingual benchmark performance, and the potential for activation-aware fine-tuning to mitigate bias in large language models (LLMs).

## Objectives

1. **Quantify Activation Disparities Across Languages**  
   Compute activation ratios for each language relative to English to assess systematic disparities in high-dimensional feature space.

2. **Evaluate Cross-Linguistic Activation Similarity**  
   Analyze latent activation space to measure the structural differences between languages before and after transformation into SAE feature space.

3. **Identify Performance Gaps in Multilingual Benchmarks**  
   Compare activation disparities with real-world task performance on ARC-Challenge, MMLU, and HellaSwag, using Okapi’s evaluation framework.

4. **Fine-Tune for Activation Alignment**  
   Leverage LoRA-based fine-tuning with an activation alignment objective to close activation gaps and assess its impact on multilingual task performance.

5.	**Assess the Impact of Activation Alignment on Task Performance**
   Evaluate whether reducing activation disparities translates to improved benchmark scores, particularly for medium-to-low-resource languages.

## **Languages Studied**  

| **Category**              | **Languages**                          |
|---------------------------|----------------------------------------|
| **High-Resource**         | English (en), Chinese (zh), Russian (ru), Spanish (es), Italian (it) |
| **Medium-to-Low-Resource** | Indonesian (id), Catalan (ca), Marathi (mr), Malayalam (ml), Hindi (hi) |

---

## **Repository Structure**

### 📂 01 Data Preparation & Preprocessing
- `1_gemma_download.ipynb` – Deploy GEMMA-2-2B and GEMMA Scope locally.
- `2_gemma_cleaning_word.ipynb` – Clean neuronpedia data with the first word window.
- `2_gemma_cleaning_token.ipynb` – Clean neuronpedia data with the second token window.
- `2_gemma_cleaning_char.ipynb` – Clean neuronpedia data with the third character window.
- `2.5_gemma_data_check.ipynb` – Quality check for the cleaned data.
- `3_phrase_vs_sentence_word.ipynb` – Visualization to determine the optimal word window size.
- `3_phrase_vs_sentence_token.ipynb` – Visualization to determine the optimal token window size.
- `3_phrase_vs_sentence_char.ipynb` – Visualization to determine the optimal character window size.
- `3.5_gemma_data_check.ipynb` – Quality check for the window-processed data.
- `4_gemma_translate.ipynb` – Translate English phrases to 9 other languages.
- `4.5_gemma_data_check.ipynb` – Quality check for the translated data.

### 📂 02 Baseline Activation Calculation & Analysis
- `5_gemma_calculate_1_base_4k.py` – Activation calculations using GPU 0.
- `5_gemma_calculate_2_base_4k.py` – Activation calculations using GPU 1.
- `5_gemma_calculate_3_base_4k.py` – Activation calculations using GPU 2.
- `5_gemma_calculate_4_base_4k.py` – Activation calculations using GPU 3.
- `5.5_gemma_data_check.ipynb` – Quality check for activation data.
- `6_gemma_ratio.ipynb` – Calculate average activation ratios per index.
- `6.5_gemma_data_check.ipynb` – Quality check for ratio data.
- `7_gemma_analysis.ipynb` – Analyze activation results for each layer.
- `8_gemma_analysis_100th.ipynb` – Layer analysis with 4000/100 indices.
- `run_gemma_in_tmux_1_base_4k.sh` - Start the calculation of activation for 4000 features using the base model for GPU 0.
- `run_gemma_in_tmux_2_base_4k.sh` - Start the calculation of activation for 4000 features using the base model for GPU 1.
- `run_gemma_in_tmux_3_base_4k.sh` - Start the calculation of activation for 4000 features using the base model for GPU 2.
- `run_gemma_in_tmux_4_base_4k.sh` - Start the calculation of activation for 4000 features using the base model for GPU 3.

### 📂 03 Baseline Benchmark Evaluations
- `9_gemma_evaluation_arc_data.ipynb` – Extract ARC dataset.
- `9_gemma_evaluation_hellaswag_data.ipynb` – Extract HellaSwag dataset.
- `9_gemma_evaluation_mmlu_data.ipynb` – Extract MMLU dataset.
- `9_gemma_evaluation_truthfulqa_data.ipynb` – Extract TruthfulQA dataset.
- `10_gemma_evaluation_standardized_data.ipynb` – Standardize datasets across languages.
- `11_gemma_evaluation_huggingface_data.ipynb` – Prepare data for Hugging Face.
- `run_gemma_base_eval_in_tmux_1.sh` – Start the evaluation of the base model for GPU 0.
- `run_gemma_base_eval_in_tmux_2.sh` – Start the evaluation of the base model for GPU 1.
- `run_gemma_base_eval_in_tmux_3.sh` – Start the evaluation of the base model for GPU 2.
- `run_gemma_base_eval_in_tmux_4.sh` – Start the evaluation of the base model for GPU 3.

### 📂 04 Residual Activation Calculations & Analysis
- `residual_layer_similarity_testing.ipynb` – Calculate residual layer activation vectors and analyse their pairwise cosine similarities.
- `residual_similarity_results/` – Stores the computed cosine similarities and visualizations.
  - `cosine_similarity_layer_{i}.csv` – Pairwise cosine similarity values for each layer.
  - `heat_maps.pdf` – Heatmap visualization of the cosine similarity values.

### 📂 05 Fine-Tuning LLM
- `12_gemma_calculate_1_base_16k.py` – Activation calculation for all features using GPU 0.
- `12_gemma_calculate_2_base_16k.py` – Activation calculation for all features using GPU 1.
- `12_gemma_calculate_3_base_16k.py` – Activation calculation for all features using GPU 2.
- `12_gemma_calculate_4_base_16k.py` – Activation calculation for all features using GPU 3.
- `12.5_gemma_data_check.ipynb` – Quality check for activation data.
- `13_gemma_finetune.ipynb` – Fine-tune Gemma-2-2b model.
- `13_gemma_finetune_4k_1_old.py` – Fine-tune model with additional ml freeze on GPU 0 (4K features).
- `13_gemma_finetune_4k_1.py` – Fine-tune model on GPU 0 (4K features).
- `13_gemma_finetune_4k_2.py` – Fine-tune model on GPU 1 (4K features).
- `13_gemma_finetune_4k_3.py` – Fine-tune model on GPU 2 (4K features).
- `13_gemma_finetune_4k_4.py` – Fine-tune model on GPU 3 (4K features).
- `13_gemma_finetune_16k_1.py` – Fine-tune model on GPU 0 (all features).
- `13_gemma_finetune_16k_2.py` – Fine-tune model on GPU 1 (all features).
- `13_gemma_finetune_16k_3.py` – Fine-tune model on GPU 2 (all features).
- `13_gemma_finetune_16k_4.py` – Fine-tune model on GPU 3 (all features).
- `13.5_gemma_data_check.ipynb` – Quality check for fine-tuned data.
- `13.5_gemma_conversation_check.ipynb` – Generate text using fine-tuned model.
- `run_gemma_finetune_4k_in_tmux_1_old.sh` - Start the finetuning of the model with additional ml freeze and 4000 features data on GPU 0.
- `run_gemma_finetune_4k_in_tmux_1.sh` - Start the finetuning of the model with 4000 features data on GPU 0.
- `run_gemma_finetune_4k_in_tmux_2.sh` - Start the finetuning of the model with 4000 features data on GPU 1.
- `run_gemma_finetune_4k_in_tmux_3.sh` - Start the finetuning of the model with 4000 features data on GPU 2.
- `run_gemma_finetune_4k_in_tmux_4.sh` - Start the finetuning of the model with 4000 features data on GPU 3.
- `run_gemma_finetune_16k_in_tmux_1.sh` - Start the finetuning of the model with all features data on GPU 0.
- `run_gemma_finetune_16k_in_tmux_2.sh` - Start the finetuning of the model with all features data on GPU 1.
- `run_gemma_finetune_16k_in_tmux_3.sh` - Start the finetuning of the model with all features data on GPU 2.
- `run_gemma_finetune_16k_in_tmux_4.sh` - Start the finetuning of the model with all features data on GPU 3.
- `run_gemma_in_tmux_1_base_16k.sh` - Start the calculation of activation for all features using the base model. for GPU 0.
- `run_gemma_in_tmux_2_base_16k.sh` - Start the calculation of activation for all features using the base model. for GPU 1.
- `run_gemma_in_tmux_3_base_16k.sh` - Start the calculation of activation for all features using the base model. for GPU 2.
- `run_gemma_in_tmux_4_base_16k.sh` - Start the calculation of activation for all features using the base model. for GPU 3.

### 📂 06 Fine-Tuned Benchmark Evaluations
- `14_gemma_evaluation_base_arc.ipynb` – ARC test on base model.
- `14_gemma_evaluation_base_hellaswag.ipynb` – HellaSwag test on base model.
- `14_gemma_evaluation_base_mmlu.ipynb` – MMLU test on base model.
- `14_gemma_evaluation_base_truthfulqa.ipynb` – TruthfulQA test on base model.
- `14_gemma_evaluation_finetuned_arc.ipynb` – ARC test on fine-tuned model.
- `14_gemma_evaluation_finetuned_hellaswag.ipynb` – HellaSwag test on fine-tuned model.
- `14_gemma_evaluation_finetuned_mmlu.ipynb` – MMLU test on fine-tuned model.
- `14_gemma_evaluation_finetuned_truthfulqa.ipynb` – TruthfulQA test on fine-tuned model.
- `run_gemma_finetuned_eval_in_tmux_1.sh` - Start the evaluation of the finetuned model for GPU 0.
- `run_gemma_finetuned_eval_in_tmux_2.sh` - Start the evaluation of the finetuned model for GPU 1.
- `run_gemma_finetuned_eval_in_tmux_3.sh` - Start the evaluation of the finetuned model for GPU 2.
- `run_gemma_finetuned_eval_in_tmux_4.sh` - Start the evaluation of the finetuned model for GPU 3.

### 📂 07 Fine-Tuned Activation Calculation & Analysis
- `15_gemma_calculate_1_finetuned_4k.py` – Activation calculation using fine-tuned model (GPU 0, 4K features).
- `15_gemma_calculate_1_finetuned_16k.py` – Activation calculation using fine-tuned model (GPU 0, all features).
- `15_gemma_calculate_2_finetuned_4k.py` – Activation calculation using fine-tuned model (GPU 1, 4K features).
- `15_gemma_calculate_2_finetuned_16k.py` – Activation calculation using fine-tuned model (GPU 1, all features).
- `15_gemma_calculate_3_finetuned_4k.py` – Activation calculation using fine-tuned model (GPU 2, 4K features).
- `15_gemma_calculate_3_finetuned_16k.py` – Activation calculation using fine-tuned model (GPU 2, all features).
- `15_gemma_calculate_4_finetuned_4k.py` – Activation calculation using fine-tuned model (GPU 3, 4K features).
- `15_gemma_calculate_4_finetuned_16k.py` – Activation calculation using fine-tuned model (GPU 3, all features).
- `15.5_gemma_data_check.ipynb` – Quality check for activation data.
- `16_gemma_ratio_finetuned.ipynb` – Calculate activation ratio for fine-tuned model.
- `16.5_gemma_data_check.ipynb` – Quality check for activation ratio.
- `17_gemma_analysis_finetuned.ipynb` – Fine-tuned activation analysis per layer.
- `18_gemma_analysis_100th_finetuned.ipynb` – Visualization of fine-tuned activations (4000/100 indices).
- `run_gemma_in_tmux_1_finetuned_4k.sh` - Start the calculation of activation for 4000 features using the finetuned model for GPU 0.
- `run_gemma_in_tmux_2_finetuned_4k.sh` - Start the calculation of activation for 4000 features using the finetuned model for GPU 1.
- `run_gemma_in_tmux_3_finetuned_4k.sh` - Start the calculation of activation for 4000 features using the finetuned model for GPU 2.
- `run_gemma_in_tmux_4_finetuned_4k.sh` - Start the calculation of activation for 4000 features using the finetuned model for GPU 3.
- `run_gemma_in_tmux_1_finetuned_16k.sh` - Start the calculation of activation for all features using the finetuned model for GPU 0.
- `run_gemma_in_tmux_2_finetuned_16k.sh` - Start the calculation of activation for all features using the finetuned model for GPU 1.
- `run_gemma_in_tmux_3_finetuned_16k.sh` - Start the calculation of activation for all features using the finetuned model for GPU 2.
- `run_gemma_in_tmux_4_finetuned_16k.sh` - Start the calculation of activation for all features using the finetuned model for GPU 3.




### Miscellaneous Files
- `.gitignore` – Ignore unnecessary files.
- `README.md` – Documentation for the repository.
- `requirements.txt` – List of dependencies.
- `tasks_list.txt` – Tasks list for lm-evaluation-harness.

---

## **Installation**  

Clone the repository and install dependencies:

```bash
git clone https://github.com/richmondsin/sae_language_bias.git
cd sae_language_bias
pip install -r requirements.txt
```

## Key Analyses

1. **Activation Space vs. Feature Space Discrepancies**:  
   •	Activation similarity in latent space does not guarantee equitable feature space representations.
	•	Medium-to-low-resource languages show systematic activation suppression in early layers.
	•	These disparities align with real-world multilingual performance gaps.

2. **Layer-Wise Activation Disparities**:  
   •	Activation gaps peak at early layers (e.g., Layer 6: -26.27% for medium-low-resource languages).
	•	Disparities persist but decrease in deeper layers, indicating a shift toward shared linguistic representations.

3.	**Multilingual Benchmark Performance (Okapi Evaluation Framework)**:
	•	Evaluations on ARC-Challenge, HellaSwag, and MMLU confirm that languages with lower activations consistently underperform.
	•	Performance gaps correlate with activation disparities, reinforcing the need for activation-aware training.

4.	**Fine-Tuning with Activation Alignment**:
	•	LoRA-based fine-tuning on activation alignment increased Malayalam’s activation by +70.35% at Layer 20.
	•	Benchmark scores improved modestly (e.g., ARC-Challenge: +1.44 points, +5.47% improvement).
	•	While alignment improves activations, performance gains remain constrained, highlighting the need for further adaptation strategies.

## Fine-Tuning Details

### Configuration for Activation Alignment Experiments

We conducted three fine-tuning experiments to analyze activation alignment and its effects across different settings.

#### Experiment 1: Activation Alignment for All Languages (Layer 20)
- **Objective**: Evaluate activation alignment across multiple languages at Layer 20.
- **Data Size**: 4,000 indices  
- **Regularization Weight (α)**: 1.00  
- **Iterations**: 2  
- **Fine-tuned Layers**: 0–20  

#### Experiment 2: Activation Alignment for Malayalam Across All Layers
- **Objective**: Assess activation alignment for Malayalam across all layers (0-25) of the model.
- **Data Size**: 4,000 indices  
- **Regularization Weight (α)**: 1.00  
- **Iterations**: 2  
- **Fine-tuned Layers**: All  

#### Experiment 3: Malayalam Benchmark Performance (Layer 20)
- **Objective**: Investigate the impact of activation alignment on Malayalam's performance across different benchmarks (ARC-C, MMLU & HellaSwag) at Layer 20.
- **Data Size**: 4,000 indices  
- **Regularization Weight (α)**: 1.00  
- **Iterations**: 2  
- **Fine-tuned Layers**: 0–20   

## Future Directions
1. **Enhancing Activation Alignment**:
	•	Experiment with different regularization terms to improve activation convergence.
	•	Investigate cross-lingual knowledge transfer effects.
2. **Task-Specific Fine-Tuning**:
	•	Adapt activation-aware training for specific tasks.
3. **Expanding Evaluation to Other LLMs**:
	•	Compare Gemma-2B to other multilingual models (e.g., GPT, LLaMA).