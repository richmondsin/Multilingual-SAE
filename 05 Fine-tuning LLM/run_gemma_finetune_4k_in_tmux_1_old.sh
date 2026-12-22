#!/bin/bash

# Run Python script inside tmux session
SESSION_NAME="gemma_lora_finetune_4k_1_old"

# Start a new tmux session, run the Python script
tmux new-session -s $SESSION_NAME -d
tmux send-keys -t $SESSION_NAME "python3 13_gemma_finetune_4k_1_old.py; tmux kill-session -t $SESSION_NAME" C-m

# Attach to the tmux session for monitoring
tmux attach-session -t $SESSION_NAME