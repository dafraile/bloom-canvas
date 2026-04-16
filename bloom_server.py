"""
bloom_server.py — infinite bloom canvas.

An infinite 2D grid of short poetic phrases. The viewport is a window you
can pan by dragging. Temperature is relative to viewport center: edges are
hot (diverse), center is cool (coherent). New cells generate as you explore.

Usage:
    python bloom_server.py --backend bonsai
    python bloom_server.py --backend fake
"""

import argparse
import asyncio
import json
import math
import random
import re

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_haiku(text: str) -> str | None:
    """Extract a 3-line haiku from model response. Returns lines joined by \n."""
    if not text:
        return None
    text = text.strip().strip('"\'`*')
    # Remove common preamble
    text = re.sub(r"^(here'?s?\s*(a|the|my|one)?\s*(haiku|poem|verse|response)\s*[:\-]\s*)", "", text, flags=re.I)
    text = re.sub(r"^(sure[!,.]?\s*)", "", text, flags=re.I)
    text = text.strip().strip('"\'`*')

    # Split into lines, clean each
    raw_lines = [l.strip().strip('"\'`*-').strip() for l in text.split("\n") if l.strip()]
    # Filter to lines with actual words
    lines = [l.lower() for l in raw_lines if len(re.findall(r"[a-zA-Z]", l)) >= 2]

    if len(lines) >= 3:
        return "\n".join(lines[:3])
    elif len(lines) == 2:
        return "\n".join(lines)
    elif len(lines) == 1:
        # Model gave one long line — try to split it into ~3 parts
        words = lines[0].split()
        if len(words) >= 6:
            # Approximate 5-7-5 word split
            return "\n".join([
                " ".join(words[:len(words)//3]),
                " ".join(words[len(words)//3:2*len(words)//3]),
                " ".join(words[2*len(words)//3:]),
            ])
        return lines[0]
    return None


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a poet composing haiku for a visual poem grid. "
    "Respond with exactly one haiku: three lines, roughly 5-7-5 syllables. "
    "Lowercase, no quotes, no titles, no explanation. Just the three lines."
)

def make_fake_generator():
    haikus = [
        "the fog lifts slowly\nrevealing what was hidden\nbeneath winter's weight",
        "a door left open\nwind carries forgotten names\nthrough the empty rooms",
        "seeds pressed in dark earth\nwaiting for the sun to call\nthem back to the light",
        "ice becoming water\nthe river remembers all\nthat we chose to lose",
        "one bird still insists\nagainst the falling silence\nnight will answer soon",
        "dust where dancers were\nthe floor still holds their rhythm\nin its creaking bones",
        "a letter folded\nbut never sent — the ink fades\nslower than the heart",
        "salt stains on driftwood\nthe sea writes in its own tongue\nno one reads it back",
        "moss on the north side\nof grief — it grows regardless\ngreen and unashamed",
        "smoke from far chimneys\nrising like questions without\nany need for answers",
        "footprints fill with rain\neach step a small erasure\nwalking into gone",
        "the clock has no hands\nyet something in it still turns\nmeasuring the dark",
        "glass holds the shape of\nbreath — transparent and fragile\nas any promise",
        "cobwebs catching light\nthe spider's mathematics\nof patience and thread",
        "rust blooms on hinges\nthe gate opens anyway\ninto the tall grass",
        "paper boats on still\nwater — each one a message\nto the other shore",
        "a bell rung in heavy air\nthe sound bends around corners\nlooking for someone",
        "candles guttering low\nthe shadows grow more honest\nnear the end of wax",
    ]
    def gen(prompt, temperature=0.95):
        return random.choice(haikus)
    return gen

def make_mlx_generator(model_name="mlx-community/Qwen2.5-3B-Instruct-4bit"):
    from mlx_lm import load, generate
    print(f"Loading {model_name} via mlx-lm...")
    model, tokenizer = load(model_name)
    print("Model loaded.")
    try:
        from mlx_lm.sample_utils import make_sampler
        has_sampler = True
    except ImportError:
        has_sampler = False
    def gen(prompt, temperature=0.95):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if has_sampler:
            from mlx_lm.sample_utils import make_sampler
            sampler = make_sampler(temp=temperature, top_p=0.9, top_k=50)
            return extract_haiku(generate(model, tokenizer, prompt=prompt_str, max_tokens=60, sampler=sampler, verbose=False))
        else:
            return extract_haiku(generate(model, tokenizer, prompt=prompt_str, max_tokens=60, temp=temperature, verbose=False))
    return gen

def make_hf_generator(model_name="Qwen/Qwen2.5-0.5B-Instruct"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {model_name} via transformers...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    def gen(prompt, temperature=0.95):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=True,
                                 temperature=temperature, top_p=0.95, pad_token_id=tokenizer.eos_token_id)
        return extract_haiku(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
    return gen


# ---------------------------------------------------------------------------
# Server state — infinite sparse grid + viewport
# ---------------------------------------------------------------------------

class CanvasState:
    def __init__(self):
        self.grid: dict[tuple[int,int], dict] = {}  # absolute coords
        self.view_r = 0   # top-left of viewport
        self.view_c = 0
        self.vis_rows = 6
        self.vis_cols = 6
        self.theme = ""
        self.step = 0
        self.temp_min = 0.0
        self.temp_max = 1.0
        # Per-cell temperature cache: (absolute_r, absolute_c) -> fixed random temp
        self._cell_temps: dict[tuple[int,int], float] = {}

    def clear(self, vis_rows, vis_cols, theme):
        self.grid = {}
        self.view_r = 0
        self.view_c = 0
        self.vis_rows = vis_rows
        self.vis_cols = vis_cols
        self.theme = theme
        self.step = 0
        self._cell_temps = {}

    def viewport_temp(self, r, c):
        """Randomized concentric temperature bands relative to viewport center.

        Ring 0 (center): range [0.0, 0.15]
        Ring 1:          range [0.1, 0.3]
        Ring 2:          range [0.25, 0.5]
        Ring 3:          range [0.4, 0.7]
        Ring 4+:         range [0.6, 1.0]

        Each cell gets a random value within its ring's range, but the value is
        stable (cached by absolute position + current viewport origin so it
        changes when the viewport moves — the same cell gets a new temp when
        it's at a different distance from center).
        """
        cr = self.view_r + (self.vis_rows - 1) / 2
        cc = self.view_c + (self.vis_cols - 1) / 2
        # Chebyshev distance = concentric squares
        ring = max(abs(r - cr), abs(c - cc))
        ring = int(round(ring))

        # Define bands: (min_temp, max_temp) per ring
        bands = [
            (0.0, 0.15),   # ring 0 — dead center
            (0.10, 0.30),   # ring 1
            (0.25, 0.50),   # ring 2
            (0.40, 0.70),   # ring 3
            (0.60, 1.00),   # ring 4+
        ]
        band_idx = min(ring, len(bands) - 1)
        lo, hi = bands[band_idx]

        # Scale by user's temp range
        lo = self.temp_min + lo * (self.temp_max - self.temp_min)
        hi = self.temp_min + hi * (self.temp_max - self.temp_min)

        # Deterministic-ish random per (cell, viewport_origin) so it's stable
        # during one viewport position but shifts when you pan
        cache_key = (r, c, self.view_r, self.view_c)
        if cache_key not in self._cell_temps:
            # Hash-based pseudo-random
            h = hash(cache_key) & 0xFFFFFFFF
            frac = (h % 10000) / 10000.0
            self._cell_temps[cache_key] = lo + frac * (hi - lo)
        return self._cell_temps[cache_key]

    def neighbors_desc(self, r, c):
        parts = []
        for dr, dc, name in [(-1,0,"above"),(1,0,"below"),(0,-1,"left"),(0,1,"right")]:
            nb = (r+dr, c+dc)
            if nb in self.grid:
                parts.append(f'{name}: "{self.grid[nb]["text"]}"')
        return "; ".join(parts) if parts else "(seed — no neighbors)"

    def visible_cells(self):
        """Return set of (r,c) tuples in current viewport."""
        cells = set()
        for r in range(self.view_r, self.view_r + self.vis_rows):
            for c in range(self.view_c, self.view_c + self.vis_cols):
                cells.add((r, c))
        return cells

    def missing_visible(self):
        """Visible cells that don't exist in the grid yet."""
        return [pos for pos in self.visible_cells() if pos not in self.grid]


state = CanvasState()
generate = None

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Dada prompt injection — force diversity via random constraints
# ---------------------------------------------------------------------------

DADA_SENSES = ["smell", "texture", "sound", "taste", "color", "weight", "temperature", "motion", "stillness", "light"]
DADA_MOODS = ["melancholy", "defiance", "wonder", "dread", "tenderness", "absurdity", "longing", "fury", "calm", "mischief"]
DADA_FORMS = [
    "write as if translating from a language that has no word for time",
    "write using only concrete nouns and verbs — no adjectives",
    "write as a telegram — terse, urgent, no articles",
    "write a contradiction that feels true",
    "write about the space between two objects",
    "write as if the reader is an insect",
    "write only what a blind person would notice",
    "write the opposite of what you mean",
    "write as if describing a photograph that doesn't exist",
    "write about something enormous using only small words",
    "write what the room would say if it could speak",
    "write as an equation between two feelings",
    "write using only words a child of five would know",
    "write about destruction as if it were beautiful",
    "write what happens in the pause between heartbeats",
]
DADA_SEEDS = [
    "rust", "velvet", "teeth", "salt", "wire", "milk", "bone", "glass",
    "feather", "iron", "honey", "ash", "mercury", "silk", "thorns",
    "vinegar", "chalk", "moss", "lightning", "clay", "smoke", "pearl",
    "gravel", "wax", "sap", "ember", "fog", "copper", "linen", "tar",
]

def dada_injection(r: int, c: int) -> str:
    """Generate a unique creative constraint for this cell position."""
    # Use position as seed for deterministic-but-varied injection
    h = hash((r, c, "dada")) & 0xFFFFFFFF
    parts = []

    # Always inject a seed word
    seed = DADA_SEEDS[h % len(DADA_SEEDS)]
    parts.append(f"Your poem must include the word \"{seed}\".")

    # 70% chance: inject a sense constraint
    if (h >> 8) % 10 < 7:
        sense = DADA_SENSES[(h >> 4) % len(DADA_SENSES)]
        parts.append(f"Focus on {sense}.")

    # 50% chance: inject a mood
    if (h >> 12) % 10 < 5:
        mood = DADA_MOODS[(h >> 16) % len(DADA_MOODS)]
        parts.append(f"The mood is {mood}.")

    # 30% chance: inject a form constraint
    if (h >> 20) % 10 < 3:
        form = DADA_FORMS[(h >> 24) % len(DADA_FORMS)]
        parts.append(f"Constraint: {form}.")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Prompts (with dada injection)
# ---------------------------------------------------------------------------

def prompt_bloom(theme, nd, r=0, c=0):
    dada = dada_injection(r, c)
    return f"Theme: {theme}\nNeighbors: {nd}\n{dada}\nWrite one haiku (3 lines, roughly 5-7-5 syllables)."

def prompt_anchor(theme, nd, current, r=0, c=0):
    dada = dada_injection(r, c)
    return f"Theme: {theme}\nThis cell reads:\n{current}\nNeighbors: {nd}\n{dada}\nRevise this haiku to fit better. Three lines."

def prompt_diverge(theme, nd, current, r=0, c=0):
    # Diverge gets extra-strong dada — always a form constraint
    form = DADA_FORMS[hash((r, c, "div")) % len(DADA_FORMS)]
    seed = DADA_SEEDS[hash((r, c, "divseed")) % len(DADA_SEEDS)]
    return (f"Theme: {theme}\nThis cell:\n{current}\nNeighbors: {nd}\n"
            f"This area is too uniform. {form}. Include the word \"{seed}\".\n"
            f"Write a haiku that breaks every pattern you see. Three lines.")

def prompt_drift(new_theme, nd, current, r=0, c=0):
    dada = dada_injection(r, c)
    return f"New theme: {new_theme}\nThis cell:\n{current}\nNeighbors: {nd}\n{dada}\nWrite a haiku for the new theme. Three lines."

def prompt_regen(theme, nd, r=0, c=0):
    dada = dada_injection(r, c)
    return f"Theme: {theme}\nNeighbors: {nd}\n{dada}\nWrite one fresh haiku. Three lines."


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

async def send_step(ws, phase, r, c, text, ghosts=None, replaced=None, temp=None):
    msg = {"phase": phase, "r": r, "c": c, "text": text, "ghosts": ghosts or [], "step": state.step}
    if replaced: msg["replaced"] = replaced
    if temp is not None: msg["temp"] = round(temp, 2)
    state.step += 1
    await ws.send_json(msg)

def _ensemble(prompt, ensemble, temperature):
    samples = []
    for _ in range(ensemble):
        t = generate(prompt, temperature=temperature)
        if t: samples.append(t)
    if not samples: samples = ["..."]
    seen, unique = set(), []
    for s in samples:
        if s not in seen: seen.add(s); unique.append(s)
    return unique[0], unique[1:]

def _word_overlap(a, b):
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb: return 0.0
    return len(wa & wb) / min(len(wa), len(wb))

def _bloom_order_for_cells(cells, existing_grid):
    """Order cells: those with existing neighbors first, then expand outward."""
    cells = set(cells)
    ordered = []
    filled = set()
    # Start with cells that have at least one existing neighbor
    def neighbor_count(r, c):
        count = 0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            if (r+dr, c+dc) in existing_grid or (r+dr, c+dc) in filled:
                count += 1
        return count

    # Seed: cells adjacent to existing content
    seeded = [(r, c) for r, c in cells if neighbor_count(r, c) > 0]
    if not seeded:
        seeded = [random.choice(list(cells))]

    for cell in seeded:
        if cell not in filled:
            filled.add(cell)
            ordered.append(cell)
            cells.discard(cell)

    while cells:
        # Pick cell with most filled/existing neighbors
        best = None
        best_score = -1
        for (r, c) in cells:
            sc = neighbor_count(r, c)
            if sc > best_score:
                best_score = sc
                best = (r, c)
        if best is None:
            best = random.choice(list(cells))
        filled.add(best)
        ordered.append(best)
        cells.discard(best)

    return ordered


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

async def do_bloom(ws, theme, vis_rows, vis_cols, ensemble):
    state.clear(vis_rows, vis_cols, theme)
    await ws.send_json({"phase": "init", "rows": vis_rows, "cols": vis_cols, "theme": theme,
                        "viewR": state.view_r, "viewC": state.view_c})

    visible = state.visible_cells()
    order = _bloom_order_for_cells(visible, state.grid)
    for i, (r, c) in enumerate(order):
        nd = state.neighbors_desc(r, c)
        temp = state.viewport_temp(r, c)
        text, ghosts = _ensemble(prompt_bloom(theme, nd, r, c), ensemble, temp)
        state.grid[(r, c)] = {"text": text, "ghosts": ghosts}
        await send_step(ws, "bloom", r, c, text, ghosts, temp=temp)
        if i % 3 == 0: await asyncio.sleep(0)

    # Revision (20%)
    await ws.send_json({"phase": "phase_label", "label": "revision"})
    keys = list(state.grid.keys())
    random.shuffle(keys)
    for (r, c) in keys[:max(1, len(keys) // 5)]:
        nd = state.neighbors_desc(r, c)
        temp = state.viewport_temp(r, c)
        new_text = generate(prompt_bloom(theme, nd, r, c), temperature=temp)
        if new_text and new_text != state.grid[(r, c)]["text"]:
            old = state.grid[(r, c)]["text"]
            state.grid[(r, c)]["ghosts"] = [old] + state.grid[(r, c)]["ghosts"]
            state.grid[(r, c)]["text"] = new_text
            await send_step(ws, "revise", r, c, new_text, state.grid[(r, c)]["ghosts"], old, temp=temp)
    await ws.send_json({"phase": "done"})


async def do_pan(ws, dr, dc, ensemble):
    """Shift viewport, generate any newly visible cells."""
    state.view_r += dr
    state.view_c += dc

    # Tell client about viewport shift
    await ws.send_json({"phase": "pan", "viewR": state.view_r, "viewC": state.view_c,
                        "dr": dr, "dc": dc})

    # Send all existing visible cells so client can render them
    visible = state.visible_cells()
    existing_visible = [(r, c) for (r, c) in visible if (r, c) in state.grid]
    for (r, c) in existing_visible:
        cell = state.grid[(r, c)]
        temp = state.viewport_temp(r, c)
        await ws.send_json({
            "phase": "existing", "r": r, "c": c, "text": cell["text"],
            "ghosts": cell.get("ghosts", []), "temp": round(temp, 2),
        })

    # Generate missing cells
    missing = state.missing_visible()
    if missing:
        await ws.send_json({"phase": "phase_label", "label": f"generating {len(missing)} new cells"})
        order = _bloom_order_for_cells(missing, state.grid)
        for i, (r, c) in enumerate(order):
            nd = state.neighbors_desc(r, c)
            temp = state.viewport_temp(r, c)
            text, ghosts = _ensemble(prompt_bloom(state.theme, nd, r, c), ensemble, temp)
            state.grid[(r, c)] = {"text": text, "ghosts": ghosts}
            await send_step(ws, "bloom", r, c, text, ghosts, temp=temp)
            if i % 2 == 0: await asyncio.sleep(0)

    await ws.send_json({"phase": "done"})


async def do_anchor(ws, keep_frac):
    visible = [(r, c) for (r, c) in state.visible_cells() if (r, c) in state.grid]
    if not visible: return
    scores = {}
    for (r, c) in visible:
        overlap, n = 0.0, 0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nb = (r+dr, c+dc)
            if nb in state.grid:
                overlap += _word_overlap(state.grid[(r,c)]["text"], state.grid[nb]["text"])
                n += 1
        scores[(r,c)] = overlap / max(n, 1)
    sorted_cells = sorted(scores, key=lambda k: scores[k])
    n_keep = max(1, int(len(sorted_cells) * keep_frac))
    anchors = set(sorted_cells[:n_keep])
    targets = [k for k in visible if k not in anchors]
    random.shuffle(targets)

    await ws.send_json({"phase": "phase_label", "label": "anchor pass"})
    for (r, c) in targets:
        nd = state.neighbors_desc(r, c)
        temp = state.viewport_temp(r, c)
        new_text = generate(prompt_anchor(state.theme, nd, state.grid[(r,c)]["text"], r, c), temperature=temp)
        if new_text and new_text != state.grid[(r,c)]["text"]:
            old = state.grid[(r,c)]["text"]
            state.grid[(r,c)]["ghosts"] = [old] + state.grid[(r,c)]["ghosts"]
            state.grid[(r,c)]["text"] = new_text
            await send_step(ws, "anchor", r, c, new_text, state.grid[(r,c)]["ghosts"], old, temp=temp)
    await ws.send_json({"phase": "done"})


async def do_diverge(ws, fraction):
    visible = [(r,c) for (r,c) in state.visible_cells() if (r,c) in state.grid]
    if not visible: return
    repetitive = []
    for (r,c) in visible:
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nb = (r+dr, c+dc)
            if nb in state.grid and _word_overlap(state.grid[(r,c)]["text"], state.grid[nb]["text"]) > 0.4:
                repetitive.append((r,c)); break
    random.shuffle(repetitive)
    n = max(1, int(len(repetitive) * fraction)) if repetitive else 0

    await ws.send_json({"phase": "phase_label", "label": f"diverge ({n} cells)"})
    for (r,c) in repetitive[:n]:
        nd = state.neighbors_desc(r, c)
        temp = min(state.temp_max + 0.1, 1.3)
        new_text = generate(prompt_diverge(state.theme, nd, state.grid[(r,c)]["text"], r, c), temperature=temp)
        if new_text and new_text != state.grid[(r,c)]["text"]:
            old = state.grid[(r,c)]["text"]
            state.grid[(r,c)]["ghosts"] = [old] + state.grid[(r,c)]["ghosts"]
            state.grid[(r,c)]["text"] = new_text
            await send_step(ws, "diverge", r, c, new_text, state.grid[(r,c)]["ghosts"], old, temp=temp)
    await ws.send_json({"phase": "done"})


async def do_drift(ws, new_theme, fraction):
    visible = [(r,c) for (r,c) in state.visible_cells() if (r,c) in state.grid]
    if not visible: return
    random.shuffle(visible)
    n = max(1, int(len(visible) * fraction))
    state.theme = new_theme

    await ws.send_json({"phase": "phase_label", "label": f"drift → {new_theme}"})
    for (r,c) in visible[:n]:
        nd = state.neighbors_desc(r, c)
        temp = state.viewport_temp(r, c)
        new_text = generate(prompt_drift(new_theme, nd, state.grid[(r,c)]["text"], r, c), temperature=temp)
        if new_text and new_text != state.grid[(r,c)]["text"]:
            old = state.grid[(r,c)]["text"]
            state.grid[(r,c)]["ghosts"] = [old] + state.grid[(r,c)]["ghosts"]
            state.grid[(r,c)]["text"] = new_text
            await send_step(ws, "drift", r, c, new_text, state.grid[(r,c)]["ghosts"], old, temp=temp)
    await ws.send_json({"phase": "done"})


async def do_regen(ws, cells):
    for [r, c] in cells:
        if (r, c) not in state.grid: continue
        nd = state.neighbors_desc(r, c)
        temp = state.viewport_temp(r, c)
        new_text = generate(prompt_regen(state.theme, nd, r, c), temperature=temp)
        if new_text:
            old = state.grid[(r,c)]["text"]
            if new_text != old:
                state.grid[(r,c)]["ghosts"] = [old] + state.grid[(r,c)]["ghosts"]
            state.grid[(r,c)]["text"] = new_text
            await send_step(ws, "regen", r, c, new_text, state.grid[(r,c)]["ghosts"],
                            old if new_text != old else None, temp=temp)
    await ws.send_json({"phase": "done"})


async def do_swap(ws, pos_a, pos_b, ensemble):
    a, b = tuple(pos_a), tuple(pos_b)
    if a not in state.grid or b not in state.grid:
        await ws.send_json({"phase": "done"}); return
    state.grid[a], state.grid[b] = state.grid[b], state.grid[a]
    for (r, c) in [a, b]:
        nd = state.neighbors_desc(r, c)
        temp = state.viewport_temp(r, c)
        await send_step(ws, "regen", r, c, state.grid[(r,c)]["text"], state.grid[(r,c)]["ghosts"], temp=temp)
    await ws.send_json({"phase": "done"})


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

app = FastAPI()

@app.get("/")
async def index():
    return HTMLResponse(FRONTEND_HTML)

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            cmd = data.get("cmd")
            try:
                if cmd == "bloom":
                    await do_bloom(ws, data.get("theme","low winter light"), data.get("rows",6), data.get("cols",6), data.get("ensemble",2))
                elif cmd == "pan":
                    await do_pan(ws, data.get("dr",0), data.get("dc",0), data.get("ensemble",2))
                elif cmd == "anchor":
                    await do_anchor(ws, data.get("keepFraction",0.3))
                elif cmd == "diverge":
                    await do_diverge(ws, data.get("fraction",0.5))
                elif cmd == "drift":
                    await do_drift(ws, data["newTheme"], data.get("fraction",0.6))
                elif cmd == "regen":
                    await do_regen(ws, data.get("cells",[]))
                elif cmd == "swap":
                    await do_swap(ws, data["a"], data["b"], data.get("ensemble",2))
                elif cmd == "set_temp":
                    state.temp_min = data.get("min", 0.6); state.temp_max = data.get("max", 1.15)
                    await ws.send_json({"phase": "done"})
                else:
                    await ws.send_json({"error": f"unknown: {cmd}"})
            except Exception as e:
                import traceback; traceback.print_exc()
                await ws.send_json({"error": str(e)})
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

FRONTEND_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>bloom canvas</title>
<style>
  *,*::before,*::after{box-sizing:border-box}
  html,body{margin:0;padding:0;background:#0e0d0b;font-family:Georgia,'Hoefler Text',serif;color:#c8c4b8;height:100%;overflow:hidden}
  .app{display:flex;height:100vh}

  .canvas-area{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px;min-width:0;position:relative}
  #phaseLabel{color:#6b6559;font-size:11px;letter-spacing:3px;text-transform:lowercase;margin-bottom:10px;min-height:1.4em}
  #viewport{
    position:relative;
    overflow:hidden;
    max-width:min(75vw,75vh);max-height:min(75vw,75vh);
    width:min(75vw,75vh);aspect-ratio:1/1;
    border:1px solid #2a2620;border-radius:2px;
    cursor:grab;
    background:#0a0908;
  }
  #viewport:active{cursor:grabbing}
  #grid{
    display:grid;gap:1px;
    width:100%;height:100%;
    background:#1a1816;
    transition:transform 0.15s ease-out;
  }
  .gcell{
    position:relative;background:#131210;
    display:flex;align-items:center;justify-content:center;
    padding:4px 5px;overflow:hidden;min-height:0;
    transition:background 0.4s;
  }
  .gcell-text{
    font-size:9px;line-height:1.4;text-align:center;color:#e8e4d8;
    opacity:0;transition:opacity 0.5s ease-out,color 0.3s;
    cursor:pointer;user-select:none;word-break:break-word;hyphens:auto;
    z-index:1;position:relative;white-space:pre-line;
  }
  .gcell-text.visible{opacity:var(--op,0.85)}
  .gcell-text.selected{text-decoration:underline;text-decoration-color:#c8a96e;text-underline-offset:3px}
  .gcell-text.phase-revise{color:#c8a96e}
  .gcell-text.phase-anchor{color:#7eb89a}
  .gcell-text.phase-diverge{color:#d47a7a}
  .gcell-text.phase-drift{color:#9a8ec8}
  .gcell-text.phase-regen{color:#e8c87a}
  .gcell-text.revised-out{opacity:0.08!important;color:#4a4540;font-style:italic;transition:opacity 0.8s,color 0.5s;pointer-events:none}
  .ghost-text{
    position:absolute;font-size:8px;color:#3a3630;font-style:italic;
    text-align:center;pointer-events:none;opacity:0;transition:opacity 0.4s;
    word-break:break-word;padding:2px;z-index:0;white-space:pre-line;
  }
  .ghost-text.visible{opacity:var(--op,0.12)}
  .temp-dot{position:absolute;bottom:2px;right:3px;width:6px;height:6px;border-radius:50%;opacity:0.7}

  #coords{position:absolute;bottom:6px;left:50%;transform:translateX(-50%);color:#2a2620;font-size:9px;letter-spacing:2px;font-variant-numeric:tabular-nums}
  #counter{margin-top:8px;color:#3a3630;font-size:10px;letter-spacing:1px;font-variant-numeric:tabular-nums}

  .sidebar{width:240px;background:#141210;border-left:1px solid #2a2620;padding:20px 14px;display:flex;flex-direction:column;gap:14px;overflow-y:auto;flex-shrink:0}
  .sidebar h2{font-size:10px;letter-spacing:3px;text-transform:uppercase;color:#5a5548;margin:0 0 5px;font-weight:normal}
  .sidebar label{display:block;font-size:10px;color:#7a7468;letter-spacing:1px;margin-bottom:3px}
  .sidebar input[type="text"],.sidebar input[type="number"]{width:100%;background:#1a1816;border:1px solid #2a2620;color:#c8c4b8;padding:4px 6px;font-family:inherit;font-size:11px;border-radius:2px;outline:none}
  .sidebar input:focus{border-color:#5a5548}
  .sidebar input[type="range"]{-webkit-appearance:none;width:100%;height:2px;background:#3a3630;outline:none;margin-top:3px}
  .sidebar input[type="range"]::-webkit-slider-thumb{-webkit-appearance:none;width:9px;height:9px;background:#8a8478;border-radius:50%;cursor:pointer}
  .rr{display:flex;align-items:center;gap:6px}
  .rr span{font-size:10px;color:#7a7468;font-variant-numeric:tabular-nums;min-width:28px;text-align:right}
  .sidebar button{width:100%;background:none;border:1px solid #2a2620;color:#8a8478;padding:5px 8px;font-family:inherit;font-size:10px;letter-spacing:2px;text-transform:lowercase;cursor:pointer;border-radius:2px;transition:border-color .2s,color .2s,background .2s}
  .sidebar button:hover:not(:disabled){border-color:#5a5548;color:#e8e4d8}
  .sidebar button:disabled{opacity:.3;cursor:default}
  .sidebar button.primary{background:#2a2620;border-color:#4a4540;color:#e8e4d8}
  .sidebar button.primary:hover:not(:disabled){background:#3a3630}
  .section{display:flex;flex-direction:column;gap:6px}
  .row2{display:grid;grid-template-columns:1fr 1fr;gap:6px}
  hr{border:none;border-top:1px solid #1e1c1a;margin:2px 0}
  .pass-btn-anchor{border-color:#2a4a38!important;color:#7eb89a!important}
  .pass-btn-diverge{border-color:#4a2a2a!important;color:#d47a7a!important}
  .pass-btn-drift{border-color:#3a2a4a!important;color:#9a8ec8!important}
  .hint{font-size:9px;color:#4a4540;margin:0;line-height:1.4}
</style>
</head>
<body>
<div class="app">
  <div class="canvas-area">
    <div id="phaseLabel"></div>
    <div id="viewport">
      <div id="grid"></div>
    </div>
    <div id="coords"></div>
    <div id="counter"></div>
  </div>
  <div class="sidebar">
    <div class="section">
      <h2>poem</h2>
      <label>theme</label>
      <input type="text" id="theme" value="the weight of forgetting">
      <div class="row2">
        <div><label>rows</label><input type="number" id="nRows" value="5" min="3" max="10"></div>
        <div><label>cols</label><input type="number" id="nCols" value="5" min="3" max="10"></div>
      </div>
      <div><label>ensemble</label><div class="rr"><input type="range" id="ensemble" min="1" max="4" value="2"><span id="ensVal">2</span></div></div>
      <button class="primary" id="bloomBtn">bloom</button>
    </div>
    <hr>
    <div class="section">
      <h2>temperature</h2>
      <p class="hint">center = cool (coherent), edges = hot (diverse).<br>drag the canvas to explore — new cells grow at the edges.</p>
      <label>center (min)</label>
      <div class="rr"><input type="range" id="tMin" min="0.0" max="0.5" step="0.05" value="0.0"><span id="tMinV">0.00</span></div>
      <label>border (max)</label>
      <div class="rr"><input type="range" id="tMax" min="0.5" max="1.5" step="0.05" value="1.0"><span id="tMaxV">1.00</span></div>
    </div>
    <hr>
    <div class="section">
      <h2>passes</h2>
      <button class="pass-btn-anchor" id="anchorBtn" disabled>anchor</button>
      <button class="pass-btn-diverge" id="divergeBtn" disabled>diverge</button>
      <label>drift theme</label>
      <input type="text" id="driftTheme" placeholder="new mood...">
      <button class="pass-btn-drift" id="driftBtn" disabled>drift</button>
    </div>
    <hr>
    <div class="section">
      <h2>interact</h2>
      <p class="hint">click cell to select, shift+click multi.<br>double-click two cells to swap them.</p>
      <button id="regenBtn" disabled>regenerate selected</button>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let ws, busy = false, R = 0, C = 0, stepCount = 0;
let viewR = 0, viewC = 0;
const cellEls = {};
const selected = new Set();
let swapFirst = null; // for double-click swap

function tempColor(t) {
  // Cold (t~0): deep blue-grey #161820. Hot (t~1): warm amber-brown #2a1c14
  const n = Math.max(0, Math.min(1, t));
  const r = Math.round(18 + n * 28);   // 18 → 46
  const g = Math.round(20 + n * 4);    // 20 → 24 (stays dark)
  const b = Math.round(28 - n * 16);   // 28 → 12
  return `rgb(${r},${g},${b})`;
}
function tempDot(t) {
  // Cold: blue-ish dot. Hot: bright amber dot.
  const n = Math.max(0, Math.min(1, t));
  const r = Math.round(80 + n * 150);   // 80 → 230
  const g = Math.round(100 + n * 40);   // 100 → 140
  const b = Math.round(140 - n * 100);  // 140 → 40
  return `rgb(${r},${g},${b})`;
}

function updateCoords() {
  $('coords').textContent = `viewport: (${viewR}, ${viewC}) to (${viewR+R-1}, ${viewC+C-1})  ·  ${Object.keys(cellEls).length} cells in view`;
}

// --- Build grid shell ---
function buildGrid(rows, cols) {
  R = rows; C = cols;
  const grid = $('grid');
  grid.innerHTML = '';
  grid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  grid.style.gridTemplateRows = `repeat(${rows}, 1fr)`;
  grid.style.transform = '';
  Object.keys(cellEls).forEach(k => delete cellEls[k]);
  selected.clear();
  swapFirst = null;

  for (let vr = 0; vr < rows; vr++) {
    for (let vc = 0; vc < cols; vc++) {
      const ar = viewR + vr, ac = viewC + vc;
      const cell = document.createElement('div');
      cell.className = 'gcell';
      cell.dataset.r = ar;
      cell.dataset.c = ac;
      grid.appendChild(cell);
      cellEls[ar+','+ac] = { container: cell, textEl: null };
    }
  }
  updateCoords();
}

// --- Render a cell ---
function renderCell(d) {
  const key = d.r + ',' + d.c;
  const entry = cellEls[key];
  if (!entry) return;
  const container = entry.container;

  if (d.temp !== undefined) {
    container.style.background = tempColor(d.temp);
    let dot = container.querySelector('.temp-dot');
    if (!dot) { dot = document.createElement('div'); dot.className = 'temp-dot'; container.appendChild(dot); }
    dot.style.background = tempDot(d.temp);
  }

  if (d.phase === 'bloom' || d.phase === 'existing') {
    // Clear old content for existing cells on pan
    if (d.phase === 'existing') {
      const oldText = container.querySelector('.gcell-text');
      if (oldText) return; // already rendered
    }
    (d.ghosts || []).forEach((g, i) => {
      const gel = document.createElement('div');
      gel.className = 'ghost-text';
      gel.textContent = g;
      gel.style.setProperty('--op', Math.max(0.06, 0.12-i*0.03).toFixed(2));
      gel.style.top = (2+i*12)+'px';
      container.appendChild(gel);
      void gel.offsetHeight;
      gel.classList.add('visible');
    });
    const tel = document.createElement('div');
    tel.className = 'gcell-text';
    tel.textContent = d.text;
    tel.style.setProperty('--op', '0.85');
    tel.dataset.r = d.r; tel.dataset.c = d.c;
    tel.addEventListener('click', onCellClick);
    tel.addEventListener('dblclick', onCellDblClick);
    container.appendChild(tel);
    void tel.offsetHeight;
    tel.classList.add('visible');
    entry.textEl = tel;
  } else {
    if (entry.textEl) {
      entry.textEl.classList.add('revised-out');
      entry.textEl.removeEventListener('click', onCellClick);
      entry.textEl.removeEventListener('dblclick', onCellDblClick);
    }
    const tel = document.createElement('div');
    tel.className = 'gcell-text phase-' + d.phase;
    tel.textContent = d.text;
    tel.style.setProperty('--op', '0.88');
    tel.dataset.r = d.r; tel.dataset.c = d.c;
    tel.addEventListener('click', onCellClick);
    tel.addEventListener('dblclick', onCellDblClick);
    container.appendChild(tel);
    void tel.offsetHeight;
    tel.classList.add('visible');
    entry.textEl = tel;
  }
  stepCount++;
  $('counter').textContent = stepCount + ' steps';
}

// --- Pan via drag on viewport ---
let panStartX = 0, panStartY = 0, isPanning = false, panDx = 0, panDy = 0;
const vp = $('viewport');

vp.addEventListener('pointerdown', e => {
  // Only pan from background, not from cell text
  if (e.target.classList.contains('gcell-text')) return;
  if (busy) return;
  isPanning = true;
  panStartX = e.clientX; panStartY = e.clientY;
  panDx = 0; panDy = 0;
  vp.setPointerCapture(e.pointerId);
  e.preventDefault();
});

vp.addEventListener('pointermove', e => {
  if (!isPanning) return;
  panDx = e.clientX - panStartX;
  panDy = e.clientY - panStartY;
  $('grid').style.transform = `translate(${panDx}px, ${panDy}px)`;
});

vp.addEventListener('pointerup', e => {
  if (!isPanning) return;
  isPanning = false;
  $('grid').style.transform = '';

  // Calculate how many cells we panned
  const cellW = vp.clientWidth / C;
  const cellH = vp.clientHeight / R;
  const dc = -Math.round(panDx / cellW);
  const dr = -Math.round(panDy / cellH);

  if (dr === 0 && dc === 0) return;

  viewR += dr; viewC += dc;
  setBusy(true);
  buildGrid(R, C);
  ws.send(JSON.stringify({cmd: 'pan', dr, dc, ensemble: parseInt($('ensemble').value)||2}));
});

// --- Cell interactions ---
function onCellClick(e) {
  if (busy) return;
  e.stopPropagation();
  const el = e.currentTarget;
  const key = el.dataset.r + ',' + el.dataset.c;
  if (!e.shiftKey) {
    selected.forEach(k => { if (cellEls[k]?.textEl) cellEls[k].textEl.classList.remove('selected'); });
    selected.clear();
  }
  if (selected.has(key)) { selected.delete(key); el.classList.remove('selected'); }
  else { selected.add(key); el.classList.add('selected'); }
  $('regenBtn').disabled = selected.size === 0 || busy;
}

function onCellDblClick(e) {
  if (busy) return;
  e.stopPropagation();
  const el = e.currentTarget;
  const pos = [parseInt(el.dataset.r), parseInt(el.dataset.c)];
  if (!swapFirst) {
    swapFirst = pos;
    el.style.outline = '1px solid #c8a96e';
    $('phaseLabel').textContent = 'double-click another cell to swap';
  } else {
    // Swap
    const prev = swapFirst;
    swapFirst = null;
    // Remove outline from first
    const prevKey = prev[0]+','+prev[1];
    if (cellEls[prevKey]?.textEl) cellEls[prevKey].textEl.style.outline = '';
    if (prev[0] === pos[0] && prev[1] === pos[1]) {
      $('phaseLabel').textContent = 'ready'; return;
    }
    setBusy(true);
    ws.send(JSON.stringify({cmd: 'swap', a: prev, b: pos, ensemble: parseInt($('ensemble').value)||2}));
  }
}

// --- UI ---
function setBusy(b) {
  busy = b;
  $('bloomBtn').disabled = b;
  $('anchorBtn').disabled = b || R === 0;
  $('divergeBtn').disabled = b || R === 0;
  $('driftBtn').disabled = b || R === 0;
  $('regenBtn').disabled = b || selected.size === 0;
}

$('ensemble').oninput = () => $('ensVal').textContent = $('ensemble').value;
$('tMin').oninput = () => { $('tMinV').textContent = parseFloat($('tMin').value).toFixed(2); sendTemp(); };
$('tMax').oninput = () => { $('tMaxV').textContent = parseFloat($('tMax').value).toFixed(2); sendTemp(); };
function sendTemp() { if (ws?.readyState===1) ws.send(JSON.stringify({cmd:'set_temp',min:parseFloat($('tMin').value),max:parseFloat($('tMax').value)})); }

$('bloomBtn').onclick = () => {
  if (busy) return;
  R = parseInt($('nRows').value)||6; C = parseInt($('nCols').value)||6;
  viewR = 0; viewC = 0;
  setBusy(true); stepCount = 0;
  buildGrid(R, C);
  ws.send(JSON.stringify({cmd:'bloom',theme:$('theme').value,rows:R,cols:C,ensemble:parseInt($('ensemble').value)||2}));
};
$('anchorBtn').onclick = () => { if(!busy){setBusy(true);ws.send(JSON.stringify({cmd:'anchor',keepFraction:0.3}));} };
$('divergeBtn').onclick = () => { if(!busy){setBusy(true);ws.send(JSON.stringify({cmd:'diverge',fraction:0.5}));} };
$('driftBtn').onclick = () => {
  if(busy) return; const nt=$('driftTheme').value.trim();
  if(!nt){$('driftTheme').focus();return;}
  setBusy(true); ws.send(JSON.stringify({cmd:'drift',newTheme:nt,fraction:0.6}));
};
$('regenBtn').onclick = () => {
  if(busy||selected.size===0) return; setBusy(true);
  const cells=Array.from(selected).map(k=>k.split(',').map(Number));
  selected.forEach(k=>{if(cellEls[k]?.textEl) cellEls[k].textEl.classList.remove('selected');});
  selected.clear();
  ws.send(JSON.stringify({cmd:'regen',cells}));
};

// Keyboard pan
document.addEventListener('keydown', e => {
  if (busy || R === 0) return;
  if (e.target.tagName === 'INPUT') return;
  let dr = 0, dc = 0;
  if (e.key === 'ArrowUp' || e.key === 'w') dr = -1;
  else if (e.key === 'ArrowDown' || e.key === 's') dr = 1;
  else if (e.key === 'ArrowLeft' || e.key === 'a') dc = -1;
  else if (e.key === 'ArrowRight' || e.key === 'd') dc = 1;
  else return;
  e.preventDefault();
  viewR += dr; viewC += dc;
  setBusy(true);
  buildGrid(R, C);
  ws.send(JSON.stringify({cmd:'pan', dr, dc, ensemble:parseInt($('ensemble').value)||2}));
});

// --- WebSocket ---
function connect() {
  const proto = location.protocol==='https:'?'wss:':'ws:';
  ws = new WebSocket(proto+'//'+location.host+'/ws');
  ws.onopen = () => { $('phaseLabel').textContent='connected — hit bloom to start'; setBusy(false); };
  ws.onmessage = e => {
    const d = JSON.parse(e.data);
    if (d.phase==='init') {
      viewR=d.viewR||0; viewC=d.viewC||0;
      $('phaseLabel').textContent=d.theme;
      updateCoords();
    } else if (d.phase==='pan') {
      // Viewport updated server-side, grid already rebuilt client-side
    } else if (d.phase==='phase_label') {
      $('phaseLabel').textContent=d.label;
    } else if (d.phase==='done') {
      setBusy(false); $('phaseLabel').textContent='ready';
      updateCoords();
    } else if (d.error) {
      console.error(d.error); setBusy(false); $('phaseLabel').textContent='error';
    } else {
      renderCell(d);
    }
  };
  ws.onclose = () => { $('phaseLabel').textContent='disconnected'; setTimeout(()=>location.reload(),3000); };
}
connect();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mlx", "hf", "fake"], default="mlx")
    p.add_argument("--model", default=None,
                   help="Override model name (default: mlx-community/Qwen2.5-3B-Instruct-4bit)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8420)
    args = p.parse_args()

    global generate
    if args.backend == "fake": generate = make_fake_generator()
    elif args.backend == "mlx": generate = make_mlx_generator(args.model or "mlx-community/Qwen2.5-3B-Instruct-4bit")
    elif args.backend == "hf": generate = make_hf_generator(args.model or "Qwen/Qwen2.5-3B-Instruct")

    print(f"\n  bloom canvas → http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

if __name__ == "__main__":
    main()
