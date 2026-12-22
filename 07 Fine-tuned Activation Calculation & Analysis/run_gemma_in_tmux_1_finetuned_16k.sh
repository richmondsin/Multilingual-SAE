#!/bin/bash

# Start a new tmux session named "gemma_session" and run the first script
tmux new-session -d -s gemma_session_1_finetuned_16k -n script1 "echo 'Starting 15_gemma_calculate_1_finetuned_16k.py...' && python 15_gemma_calculate_1_finetuned_16k.py && echo 'Finished 15_gemma_calculate_1_finetuned_16k.py'"

# Attach to the tmux session
tmux attach -t gemma_session_1_finetuned_16k