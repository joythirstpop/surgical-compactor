# Surgical Compactor

Hermes Agent context engine plugin for surgical compression via [LLMLingua-2](https://github.com/microsoft/LLMLingua).

Replaces Hermes' default adaptive compactor with a surgical approach that preserves head and tail messages intact while compressing only the middle section using relevance-weighted token pruning.

## Architecture

```
Hermes Agent
  └── Context Engine: surgical-compactor
        └── LLMLingua-2 Server (local, GPU)
              └── /compress endpoint
```

## Prerequisites

- **Hermes Agent** installed and running
- **GPU** for LLMLingua-2 (tested on RTX 3060 Ti, any CUDA-capable GPU works)
- **Python 3.10+**

## Installation

### 1. Install the LLMLingua-2 server

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install llmlingua fastapi uvicorn torch transformers

# Start the server (runs on port 5000 by default)
python llmlingua_server.py --device cuda:0
```

**Server options:**
| Flag | Default | Description |
|------|---------|-------------|
| `--device` | `cuda:0` | Device to load model on (use `cpu` for CPU-only) |
| `--port` | `5000` | Port to listen on |
| `--model` | `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` | HuggingFace model name |

### 2. Install the plugin

```bash
# Clone and copy to Hermes plugins directory
git clone https://github.com/joythirstpop/surgical-compactor.git
cp surgical-compactor/surgical_compactor.py \
    ~/.hermes/hermes-agent/plugins/context_engine/surgical-compactor/__init__.py
```

### 3. Configure Hermes

In your `config.yaml` (global or profile-level):

```yaml
context:
  engine: surgical-compactor
  compression:
    threshold: 0.5
    target_ratio: 0.25
```

Disable conflicting context engines:
```yaml
plugins:
  disabled:
    - hermes-lcm
    - sequential-chunk
    - llama-watchdog
```

## Configuration

### Compression rate

Edit `rate` in the `compress()` method of `surgical_compactor.py` (default: 0.65).

| Rate | Retention | Compression | Health |
|------|-----------|-------------|--------|
| 0.33 | 40% | 21% | RED |
| 0.50 | 43% | 32% | RED |
| **0.65** | **80%** | **45%** | **YELLOW (recommended)** |
| 0.80 | 87% | 53% | YELLOW |

LLMLingua-2 has a non-linear threshold at ~0.60-0.65. Below this, structured data (numbers, paths, config values) is aggressively pruned.

### Threshold behavior

The compression threshold is derived from:
```
max(int(model_context_length × config_threshold), MINIMUM_CONTEXT_LENGTH)
```

With a 96K context model and 50% configured threshold:
- Raw: 48K
- Effective: 64K (floored by `MINIMUM_CONTEXT_LENGTH=64000` in Hermes core)

Context oscillates between ~16K (post-compression) and ~64K (pre-compression).

## Verification

After restart, check agent.log:
```bash
grep SurgicalCompactor ~/.hermes/logs/agent.log | tail -5
```

You should see entries like:
```
SurgicalCompactor: Compressing N messages (X:Y) via LLMLingua-2...
SurgicalCompactor: Compressed N messages -> 1 summary. Total: A -> B messages.
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `AdaptiveCompactor` in logs instead of `SurgicalCompactor` | Check `context.engine` in config.yaml, disable conflicting plugins |
| Compression fails with connection error | Verify LLMLingua server is running on port 5000 |
| OOM on GPU | Reduce context window or use `--device cpu` for the server |
| No compression firing | Check threshold — Hermes floors at 64K minimum |

## License

MIT
