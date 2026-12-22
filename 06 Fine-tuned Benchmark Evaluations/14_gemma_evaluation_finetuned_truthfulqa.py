import os

# List of languages for TruthfulQA evaluation
languages = ['en', 'zh', 'ru', 'es', 'it', 'id', 'ca', 'mr', 'ml', 'hi']

# Directory to save results
target_layer = 20
data_size = '4k'
gpu_num = 1
results_dir = f"./models/evaluation_results/truthfulqa_output_layer_{target_layer}_{data_size}_{gpu_num}"
os.makedirs(results_dir, exist_ok=True)

# Subtasks for TruthfulQA
tasks = ['mc1', 'mc2']

model_name = f"richmondsin/finetuned-gemma-2-2b-output-layer-{target_layer}-{data_size}-{gpu_num}"

# Iterate through each language and task, then run the command
for lang in languages:
    for task in tasks:
        output_path = os.path.join(results_dir, f"{lang}_{task}_results.json")
        task_name = f"truthfulqa_{lang}_{task}"
        command = f"""lm_eval --model hf \
            --model_args pretrained={model_name},dtype=float16 \
            --tasks {task_name} \
            --device cuda:3 \
            --num_fewshot=5 \
            --log_samples \
            --output_path {output_path} \
            --hf_hub_log_args details_repo_name=finetuned_{task_name}_output_layer_{target_layer}_results,push_results_to_hub=True,push_samples_to_hub=True,public_repo=True \
            --batch_size auto"""
        print(f"Running command for language: {lang}, task: {task}")
        os.system(command)

print("TruthfulQA evaluation completed for all languages and tasks.")