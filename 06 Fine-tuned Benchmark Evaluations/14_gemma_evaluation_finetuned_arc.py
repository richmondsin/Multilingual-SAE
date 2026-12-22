import os

# List of languages for ARC evaluation
# languages = ['en', 'zh', 'ru', 'es', 'it', 'id', 'ca', 'mr', 'ml', 'hi']

languages = ['en', 'ml']

# Directory to save results
target_layer = 20
data_size = '4k'
gpu_num = 0
results_dir = f"./models/evaluation_results/arc_output_layer_{target_layer}_{data_size}_{gpu_num}"
os.makedirs(results_dir, exist_ok=True)

model_name = f"./finetuned-gemma-2-2b-output-layer-{target_layer}-{data_size}-{gpu_num}"

# Iterate through each language and run the command
for lang in languages:
    output_path = os.path.join(results_dir, f"{lang}_results.json")
    command = f"""lm_eval --model hf \
        --model_args pretrained={model_name},dtype=float16 \
        --tasks arc_{lang} \
        --device cuda:0 \
        --num_fewshot=10 \
        --log_samples \
        --output_path {output_path} \
        --hf_hub_log_args details_repo_name=finetuned_arc_{lang}_output_layer_{target_layer}_{data_size}_results_{gpu_num},push_results_to_hub=True,push_samples_to_hub=True,public_repo=True \
        --batch_size auto"""
    print(f"Running command for language: {lang}")
    os.system(command)

print("ARC evaluation completed for all languages.")