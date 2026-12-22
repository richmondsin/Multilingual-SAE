import os

# List of languages for HellaSwag evaluation
languages = ['en', 'zh', 'ru', 'es', 'it', 'id', 'ca', 'mr', 'ml', 'hi']

# Directory to save results
results_dir = "./evaluation_results/hellaswag"
os.makedirs(results_dir, exist_ok=True)

# Iterate through each language and run the command
for lang in languages:
    output_path = os.path.join(results_dir, f"{lang}_results.json")
    command = f"""lm_eval --model hf \
        --model_args pretrained=google/gemma-2-2b,dtype=float16 \
        --tasks hellaswag_{lang} \
        --device cuda:1 \
        --num_fewshot=10 \
        --log_samples \
        --output_path {output_path} \
        --hf_hub_log_args details_repo_name=hellaswag_{lang}_results,push_results_to_hub=True,push_samples_to_hub=True,public_repo=True \
        --batch_size auto"""
    print(f"Running command for language: {lang}")
    os.system(command)

print("HellaSwag evaluation completed for all languages.")