# Installation Guide

## 1. Create a Conda Environment
At the moment **only Conda-managed environments are supported**.

```bash
conda create -n climaiscore python=3.11
conda activate climaiscore
```

---

## 2. Install XCLIM-AI

Follow the installation instructions provided in the official repository:

🔗 https://github.com/JGrassi97/xclim-AI

Clone the repository and install the package as described there.

---

## 3. Install Climsight (XCLIM Integration Version)

To use Climsight with XCLIM-AI integration, install the forked version:

🔗 https://github.com/JGrassi97/climsight/tree/xclim-ai

Make sure to checkout the correct branch:

```bash
git clone https://github.com/JGrassi97/climsight.git
cd climsight
git checkout xclim-ai
pip install -e .
```

---

## 4. Define API Keys

Export the required provider keys before running the evaluation:

```bash
export OPENAI_API_KEY=...
export GEMINI_API_KEY=...
export LANGSMITH_API_KEY=...
```

---

## 5. Configuration

To run the evaluation pipeline, update the main YAML configuration file (e.g., `analysis/config.yaml`).

Replace the placeholders below with proper paths:

```
<PATH_TO_CLIMSIGHT_CONFIG>
<PATH_TO_CLIMSIGHT_SRC>
<PATH_TO_CLIMSIGHT_ROOT>
<PATH_TO_XCLIM_AI>
<PATH_TO_CLIMSIGHT_XCLIM_CONFIG>
<LOCAL_DATASET_PATH>
<LANGSMITH_API_KEY>
```

### Ollama Local Models

If you want to use local evaluation models, ensure that **Ollama is installed and running**:

```bash
ollama run llama3.1
```

---

## 6. Run the Evaluation

From the project root:

```bash
cd analysis
python run_evaluation.py
```

This will automatically create the directory structure:

```
outputs/
   responses/
   scores/
   reports/
```

Each folder contains the generated outputs for the configured models and agents.

---
