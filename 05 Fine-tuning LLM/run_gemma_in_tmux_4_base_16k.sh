#!/bin/bash

# Start a new tmux session named "gemma_session" and run the first script
tmux new-session -d -s gemma_session_4_base_16k -n script4 "echo 'Starting 12_gemma_calculate_4_base_16k.py...' && python 12_gemma_calculate_4_base_16k.py && echo 'Finished 12_gemma_calculate_4_base_16k.py'"

# Attach to the tmux session
tmux attach -t gemma_session_4_base_16k