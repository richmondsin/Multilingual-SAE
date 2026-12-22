#!/bin/bash

# Start a new tmux session named "gemma_session" and run the first script
tmux new-session -d -s gemma_session_2_base_4k -n script2 "echo 'Starting 5_gemma_calculate_2_base_4k.py...' && python 5_gemma_calculate_2_base_4k.py && echo 'Finished 5_gemma_calculate_2_base_4k.py'"

# Attach to the tmux session
tmux attach -t gemma_session_2_base_4k