# Bloom Canvas

An infinite 2D grid of AI-generated haiku. Words bloom outward from seed cells, each poem conditioned on its neighbors. Drag to pan and explore — new cells generate at the edges as you go.

Built on small local LLMs (Qwen2.5-3B-Instruct-4bit via MLX), running entirely on your machine.

![Bloom Canvas Screenshot](screenshot.png)

## How it works

**Bloom order**: Generation starts from random seed cells and expands outward, always filling the cell with the most existing neighbors next — like ink blooming into paper.

**Neighbor conditioning**: Each haiku is prompted with the text of its adjacent cells (above, below, left, right), so the poem develops local coherence while remaining globally varied.

**Spatial temperature**: Cells near the viewport center generate at low temperature (coherent, grounded). Edge cells run hot (diverse, surprising). Temperature is randomized within concentric bands — no two adjacent cells get the same value.

**Dada injection**: Every cell receives a unique creative constraint based on its grid position: a mandatory seed word (rust, velvet, bone, mercury...), a sensory focus (smell, texture, sound...), a mood (defiance, tenderness, absurdity...), and sometimes a radical form constraint ("write as a telegram", "write the opposite of what you mean"). This breaks the model out of repetitive patterns.

**Infinite canvas**: The grid extends infinitely in all directions. Drag to pan — old cells persist, new cells grow at the edges. Pan back and your earlier poems are still there.

## Quick start

Requires **Apple Silicon** (M1/M2/M3/M4) for the MLX backend.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run with Qwen 3B (downloads ~2GB on first run)
python bloom_server.py

# Or test without a model (instant fake haiku)
python bloom_server.py --backend fake
```

Open http://127.0.0.1:8420 in your browser.

## Usage

### Controls (sidebar)

- **Theme**: the mood that guides all generation
- **Rows/Cols**: viewport size (5x5 default — 25 haiku per view)
- **Ensemble**: samples per cell (higher = more ghost alternatives)
- **Bloom**: start fresh generation
- **Temperature sliders**: control the cool-center / hot-edge gradient

### Passes (layer on top of bloom)

- **Anchor**: keep the most unique cells, regenerate the rest with full neighbor context
- **Diverge**: target repetitive cells with pattern-breaking prompts (runs extra hot)
- **Drift**: shift the theme mid-poem — enter a new mood and 60% of cells evolve

### Interaction

- **Drag canvas background**: pan the infinite grid
- **Arrow keys / WASD**: pan one cell at a time
- **Click cell**: select (shift+click for multi-select)
- **Regenerate selected**: re-roll selected cells
- **Double-click two cells**: swap their positions

## Architecture

```
bloom_server.py    — FastAPI + WebSocket server, model loading, generation logic
bloom_canvas_1.py  — original CLI version (single-word grid, static HTML output)
```

The server loads the model once at startup, holds the infinite grid in memory, and streams generation steps to the browser over a WebSocket. The frontend renders cells as they arrive — no pre-computation.

## Backends

| Backend | Model | Size | Speed | Quality |
|---------|-------|------|-------|---------|
| `--backend mlx` (default) | Qwen2.5-3B-Instruct-4bit | ~2GB | ~50 tok/s | Best |
| `--backend mlx --model prism-ml/Bonsai-1.7B-mlx-1bit` | Bonsai 1-bit | ~285MB | ~290 tok/s | Fast but repetitive |
| `--backend hf` | Qwen2.5-3B-Instruct | ~6GB | Slower | Good |
| `--backend fake` | None | 0 | Instant | Pre-written haiku |

## Inspiration

This project was inspired by [Introspective Diffusion Language Models](https://introspective-diffusion.github.io/) and the idea that text generation can work like painting: start with a canvas, fill it in non-sequentially, step back, revise, let regions develop their own character.

## License

MIT
