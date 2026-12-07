#!/bin/bash
#SBATCH --job-name=train-lora
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=train_lora_%j.log
set -e
OLD=/vol/csedu-nobackup/course/I00041_informationretrieval/users/juannavarro/project/total-recall-qa
cd /vol/csedu-nobackup/course/I00041_informationretrieval/users/juannavarro/project/deep-research-agent-IR-project/total-recall-qa
source $OLD/.venv312/bin/activate
export HF_HOME=$OLD/hf_cache
nvidia-smi -L
python c6_lora/train_lora.py
