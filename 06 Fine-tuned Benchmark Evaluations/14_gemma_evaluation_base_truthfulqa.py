import os

# List of languages for TruthfulQA evaluation
languages = ['en', 'zh', 'ru', 'es', 'it', 'id', 'ca', 'mr', 'ml', 'hi']

# Directory to save results
results_dir = "./evaluation_results/truthfulqa"
os.makedirs(results_dir, exist_ok=True)

# Subtasks for TruthfulQA
tasks = ['mc1', 'mc2']

# Iterate through each language and task, then run the command
for lang in languages:
    for task in tasks:
        output_path = os.path.join(results_dir, f"{lang}_{task}_results.json")
        task_name = f"truthfulqa_{lang}_{task}"
        command = f"""lm_eval --model hf \
            --model_args pretrained=google/gemma-2-2b,dtype=float16 \
            --tasks {task_name} \
            --device cuda:3 \
            --num_fewshot=5 \
            --log_samples \
            --output_path {output_path} \
            --hf_hub_log_args details_repo_name={task_name}_results,push_results_to_hub=True,push_samples_to_hub=True,public_repo=True \
            --batch_size auto"""
        print(f"Running command for language: {lang}, task: {task}")
        os.system(command)

print("TruthfulQA evaluation completed for all languages and tasks.")