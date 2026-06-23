# Surgical Compactor

Hermes Agent context engine plugin for surgical compression via LLMLingua-2.

## Overview

Replaces Hermes' default adaptive compactor with a surgical approach that:
- Preserves head (system prompt + first exchange) and tail (recent messages) intact
- Compresses only the middle section via LLMLingua-2's relevance scoring
- Runs against a local LLMLingua-2 server (GPU-accelerated)
- Configurable retention rate (default: 0.65 — calibrated for 80% fact retention)

## Requirements

- Hermes Agent with plugin system
- LLMLingua-2 server running on `http://127.0.0.1:5000/compress`
- Local GPU for LLMLingua-2 (tested on RTX 3060 Ti)

## Installation

1. Copy `surgical_compactor.py` to your Hermes plugins directory:
   ```
   ~/.hermes/hermes-agent/plugins/context_engine/surgical-compactor/__init__.py
   ```

2. Enable in config.yaml:
   ```yaml
   context:
     engine: surgical-compactor
   ```

3. Disable conflicting context engines (e.g., `hermes-lcm`, `sequential-chunk`)

## Configuration

### Compression rate

Edit `rate` in the `compress()` method (default: 0.65).

| Rate | Retention | Compression | Health |
|------|-----------|-------------|--------|
| 0.33 | 40% | 21% | RED |
| 0.50 | 43% | 32% | RED |
| **0.65** | **80%** | **45%** | **YELLOW (recommended)** |
| 0.80 | 87% | 53% | YELLOW |

LLMLingua-2 has a non-linear threshold at ~0.60-0.65. Below this, structured data (numbers, paths, config values) is aggressively pruned.

### Threshold

The compression threshold is derived from:
```
max(int(model_context_length × config_threshold), MINIMUM_CONTEXT_LENGTH)
```

With a 96K context model and 50% configured threshold:
- Raw: 48K
- Effective: 64K (floored by MINIMUM_CONTEXT_LENGTH=64000)

## Architecture

```
Hermes Agent
  └── Context Engine: surgical-compactor
        └── LLMLingua-2 Server (local, GPU)
              └── /compress endpoint
```

## Testing

Run compression quality tests:
```bash
python /home/jimshit/hermes-warm/projects/compression-tests/run_test.py \
  --endpoint compressed --rate 0.65
```

## License

MIT
