#!/bin/bash

# Load HF_TOKEN from .env file
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
    echo "HF_TOKEN loaded from .env file."
else
    echo ".env file not found. Ensure it exists in the current directory."
    exit 1
fi

# Ensure HF_TOKEN is set
if [ -z "$HF_TOKEN" ]; then
    echo "HF_TOKEN is not set. Please ensure it is present in the .env file."
    exit 1
fi

# Start a new tmux session named "gemma_eval_finetuned_truthfulqa" and run the Python script
tmux new-session -d -s gemma_eval_finetuned_truthfulqa -n gemma_script "echo 'Starting 14_gemma_evaluation_finetuned_truthfulqa.py...' && python 14_gemma_evaluation_finetuned_truthfulqa.py && echo 'Finished 14_gemma_evaluation_finetuned_truthfulqa.py'"

# Attach to the tmux session
tmux attach-session -t gemma_eval_finetuned_truthfulqa