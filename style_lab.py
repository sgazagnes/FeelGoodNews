#!/usr/bin/env python3
"""
Zero-GPT-Cost Image Style & Prompt Length Lab for FeelGoodNews.

Lets you test different artistic styles, prompt lengths (simple / medium / extended),
and Cloudflare Workers AI models on fixed category benchmark subjects — spending
0 OpenAI tokens and only ~26 Neurons per 512x512 image on flux-2-klein-4b
(~780 Neurons = <8% of 1 day's free quota for a full 5x6 matrix!).

Usage:
  # 1. Experiment A: 5 benchmark topics x 6 distinct styles (30 images, ~780 Neurons = free)
  python style_lab.py --experiment styles

  # 2. Experiment B: Simple vs Medium vs Extended prompt length on your favorite styles
  python style_lab.py --experiment length --styles vintage_poster flat_vector

  # 3. Experiment C: Compare flux-2-klein-4b vs phoenix-1.0 on hard geometry/science traps
  python style_lab.py --experiment models --topics technology health --styles vintage_poster painterly_gouache

  # Filter to fewer topics/styles anytime to spend even fewer Neurons:
  python style_lab.py --experiment styles --topics space technology health

Output:
  staging_public/style_lab/         (cached PNGs — re-runs skip already generated files!)
  staging_public/style_lab.html     (interactive comparison matrix with Star/Pick selector)
"""

from __future__ import annotations

import argparse
import html
import os
from typing import Dict, List

from src.config import Settings
from src.llm_analyzer import LLMAnalyzer

# 5 fixed benchmark subjects covering FeelGoodNews categories + known diffusion traps
BENCHMARK_TOPICS: Dict[str, Dict[str, str]] = {
    "space": {
        "label": "Space (Spacecraft & Star)",
        "simple": "A sleek silver spacecraft gliding toward a bright distant star in deep dark space",
        "medium": "A solitary silver deep-space probe gliding toward a bright golden star amid distant swirling cosmic dust clouds in deep midnight space",
        "extended": (
            "A sleek symmetrical deep-space explorer probe with unfolded golden solar wings gliding diagonally across "
            "a vast midnight-blue cosmos toward a radiant distant star cluster, framed by soft teal and amber dust clouds "
            "with crisp pinpoints of starlight and expansive empty space"
        ),
    },
    "technology": {
        "label": "Technology (Electric Aircraft Trap)",
        "simple": "A clean white two-wing electric airplane gliding peacefully above sunlit clouds",
        "medium": "A sleek modern white electric airplane with two clean wings gliding peacefully over a soft sea of golden-hour clouds against a pale blue sky",
        "extended": (
            "Side-profile view of a sleek symmetrical white electric passenger airplane with two slim wings and a single "
            "clean tail fin cruising calmly above a sunlit layer of fluffy clouds at dawn, warm golden sunlight catching "
            "the fuselage against a serene gradient sky"
        ),
    },
    "health": {
        "label": "Health (Flu Virus / Science Trap)",
        "simple": "A microscopic spherical virus gently dissolving into tiny pale particles in calm teal space",
        "medium": "A single detailed microscopic spherical flu virus gently breaking apart and dissolving into calm pale mist across a deep teal scientific background",
        "extended": (
            "A centered microscopic spherical influenza virus with delicate radial surface spikes gradually dissolving on "
            "its right side into fine translucent pale-blue particles drifting away into clean open air, soft directional "
            "rim light against a deep calm slate-teal backdrop"
        ),
    },
    "environment": {
        "label": "Environment (Wild River Restoration)",
        "simple": "A clear turquoise mountain river winding through a lush green valley at sunrise",
        "medium": "Silver salmon leaping through clear turquoise rapids in a lush green mountain river valley bathed in warm morning sunlight",
        "extended": (
            "Two sleek silver salmon arcing gracefully out of clear turquoise river rapids between mossy boulders, "
            "framed by tall pine trees and misty sunlit canyon walls rising into a pale warm morning sky with calm "
            "water reflections in the foreground"
        ),
    },
    "everyday_heroes": {
        "label": "Everyday Heroes / Culture (Community Garden)",
        "simple": "A sunlit neighborhood garden with raised wooden flower beds and a cozy archway",
        "medium": "A warm sunlit urban community garden with raised wooden beds overflowing with tomatoes, sunflowers, and climbing vines over a brick archway",
        "extended": (
            "A quiet sunlit neighborhood courtyard transformed into a thriving community garden, terraced wooden planters "
            "filled with blooming sunflowers, leafy herbs, and bright red tomatoes beside a curved terracotta brick archway, "
            "watering cans resting on warm stone pavers under dappled afternoon light"
        ),
    },
}

# 6 genuinely distinct, human-feeling artistic styles (designed to avoid glossy AI slop)
LAB_STYLES: Dict[str, Dict[str, str]] = {
    "vintage_poster": {
        "label": "A. Vintage Travel / NASA Poster",
        "suffix": (
            "Vintage mid-century travel and NASA poster art, simplified bold iconic silhouettes, "
            "smooth retro screenprint color gradients, crisp clean edges, subtle warm paper texture"
        ),
    },
    "flat_vector": {
        "label": "B. Flat Editorial Vector (Kurzgesagt)",
        "suffix": (
            "Clean modern flat geometric editorial vector illustration, bold simplified shapes, "
            "harmonious curated color palette, crisp layered depth, zero photographic texture, uncluttered design"
        ),
    },
    "paper_cut": {
        "label": "C. Tactile Paper-Cut Collage",
        "suffix": (
            "Handcrafted layered paper-cut collage editorial illustration, thick matte colored art paper cutouts, "
            "gentle physical drop shadows between layers, tactile fibrous paper grain, charming clean composition"
        ),
    },
    "ink_watercolor": {
        "label": "D. Loose Ink & Watercolor",
        "suffix": (
            "Editorial magazine illustration in delicate black fountain-pen ink linework and transparent "
            "watercolor washes on cold-press cotton paper, airy white space, organic human brushstrokes"
        ),
    },
    "painterly_gouache": {
        "label": "E. Warm Painterly Gouache",
        "suffix": (
            "Warm editorial gouache painting inspired by hand-painted animated film backgrounds, "
            "rich opaque matte brushwork, dappled natural lighting, atmospheric depth, harmonious earthy colors"
        ),
    },
    "woodblock_riso": {
        "label": "F. Modern Woodblock / Risograph",
        "suffix": (
            "Modern Japanese woodblock and three-color risograph editorial print on warm off-white paper, "
            "crisp carved linework, limited harmonious spot colors, authentic ink grain and print texture"
        ),
    },
}


def build_lab_html(
    title: str,
    subtitle: str,
    rows: List[str],
    row_labels: Dict[str, str],
    cols: List[str],
    col_labels: Dict[str, str],
    cells: Dict[tuple, Dict],
    out_html: str,
) -> str:
    out_dir = os.path.dirname(out_html)
    header_cells = "".join(f"<th>{html.escape(col_labels[c])}</th>" for c in cols)

    body_rows = []
    for r in rows:
        tds = [f'<td class="row-head">{html.escape(row_labels[r])}</td>']
        for c in cols:
            cell = cells.get((r, c))
            if not cell:
                tds.append('<td class="empty">—</td>')
                continue
            img_path = cell.get("img_path")
            if img_path and os.path.exists(img_path):
                rel = os.path.relpath(img_path, out_dir)
                mtime = int(os.path.getmtime(img_path))
                img_html = f'<img src="{html.escape(rel)}?v={mtime}" loading="lazy" alt="{html.escape(r + " " + c)}" />'
            else:
                img_html = '<div class="fail">Generation failed</div>'

            prompt_esc = html.escape(cell.get("prompt", ""))
            model_short = html.escape(cell.get("model", "").split("/")[-1])
            pick_id = f"{r}::{c}"
            tds.append(
                f"""
                <td>
                  <div class="cell" data-row="{html.escape(r)}" data-col="{html.escape(c)}">
                    <div class="img-box">{img_html}</div>
                    <div class="cell-bar">
                      <span class="tag">{model_short}</span>
                      <button class="pick-btn" onclick="togglePick('{html.escape(r)}', '{html.escape(c)}', this)">☆ Pick</button>
                    </div>
                    <details class="prompt-box">
                      <summary>View prompt</summary>
                      <p>{prompt_esc}</p>
                    </details>
                  </div>
                </td>
                """
            )
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0a0f17; color: #f1f5f9; margin: 0; padding: 20px; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 18px; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .sub {{ margin: 0; color: #94a3b8; font-size: 14px; }}
    .summary-bar {{ background: #111b27; border: 1px solid #24364a; border-radius: 12px; padding: 12px 16px; min-width: 320px; max-width: 560px; }}
    .summary-bar h3 {{ margin: 0 0 6px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; color: #34d399; }}
    #picks-out {{ font-family: ui-monospace, monospace; font-size: 12.5px; color: #cbd5e1; white-space: pre-wrap; margin: 0; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: separate; border-spacing: 12px; width: 100%; }}
    th {{ background: #132030; color: #e2e8f0; padding: 10px 12px; border-radius: 10px; font-size: 13px; text-align: center; position: sticky; top: 0; z-index: 2; }}
    td {{ vertical-align: top; }}
    td.row-head {{ background: #132030; border-radius: 10px; padding: 14px 12px; font-weight: 700; font-size: 13.5px; color: #38bdf8; min-width: 150px; max-width: 180px; }}
    .cell {{ background: #121b26; border: 2px solid #1e2d3d; border-radius: 14px; overflow: hidden; width: 250px; transition: border-color 0.15s; }}
    .cell.picked {{ border-color: #34d399; box-shadow: 0 0 0 2px rgba(52, 211, 153, 0.25); }}
    .img-box {{ width: 250px; height: 250px; background: #090e15; }}
    .img-box img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .fail {{ height: 100%; display: flex; align-items: center; justify-content: center; color: #f87171; font-size: 13px; }}
    .cell-bar {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 10px; gap: 6px; }}
    .tag {{ font-size: 11px; color: #94a3b8; background: #1e293b; padding: 2px 7px; border-radius: 999px; }}
    .pick-btn {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }}
    .cell.picked .pick-btn {{ background: #059669; border-color: #34d399; color: #fff; }}
    .prompt-box {{ padding: 0 10px 10px; font-size: 11.5px; color: #94a3b8; }}
    .prompt-box summary {{ cursor: pointer; color: #7dd3fc; }}
    .prompt-box p {{ margin: 6px 0 0; line-height: 1.4; color: #cbd5e1; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{html.escape(title)}</h1>
      <p class="sub">{html.escape(subtitle)}</p>
    </div>
    <div class="summary-bar">
      <h3>Your Picks (click ☆ Pick on each row)</h3>
      <pre id="picks-out">None selected yet</pre>
    </div>
  </header>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Topic</th>
          {header_cells}
        </tr>
      </thead>
      <tbody>
        {''.join(body_rows)}
      </tbody>
    </table>
  </div>
  <script>
    const picks = {{}};
    function togglePick(row, col, btn) {{
      const cell = btn.closest('.cell');
      if (picks[row] === col) {{
        delete picks[row];
        cell.classList.remove('picked');
        btn.textContent = '☆ Pick';
      }} else {{
        document.querySelectorAll(`.cell[data-row="${{row}}"]`).forEach(el => {{
          el.classList.remove('picked');
          const b = el.querySelector('.pick-btn');
          if (b) b.textContent = '☆ Pick';
        }});
        picks[row] = col;
        cell.classList.add('picked');
        btn.textContent = '★ Picked';
      }}
      const lines = Object.entries(picks).map(([r, c]) => `${{r}}: ${{c}}`);
      document.getElementById('picks-out').textContent = lines.length ? lines.join('\\n') : 'None selected yet';
    }}
  </script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_html


WINNING_STYLE_BY_TOPIC: Dict[str, str] = {
    "space": "painterly_gouache",
    "technology": "woodblock_riso",
    "health": "woodblock_riso",
    "environment": "vintage_poster",
    "everyday_heroes": "ink_watercolor",
}


def run_lab(
    experiment: str,
    topics: List[str],
    styles: List[str],
    model: str,
    output_root: str = "staging_public",
    force: bool = False,
) -> str:
    settings = Settings.from_env(output_dir=output_root)
    if not settings.cf_api_token or not settings.cf_account_id:
        raise RuntimeError(
            "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must be set (in .env or shell)."
        )

    analyzer = LLMAnalyzer(
        openai_api_key=None,  # Strictly 0 GPT tokens!
        cf_api_token=settings.cf_api_token,
        cf_account_id=settings.cf_account_id,
        cf_image_model=model,
    )

    lab_dir = os.path.join(output_root, "style_lab")
    os.makedirs(lab_dir, exist_ok=True)
    cells: Dict[tuple, Dict] = {}

    if experiment == "styles":
        cols = styles
        col_labels = {s: LAB_STYLES[s]["label"] for s in cols}
        total = len(topics) * len(cols)
        print(f"🧪 Style Lab [styles] | {len(topics)} topics × {len(cols)} styles = {total} images | model={model} | GPT tokens=0")
        count = 0
        for t in topics:
            subject = BENCHMARK_TOPICS[t]["medium"]
            for s in cols:
                count += 1
                prompt = f"{subject}. {LAB_STYLES[s]['suffix']}."
                key_name = f"styles_{t}_{s}_{model.split('/')[-1]}"
                print(f"[{count}/{total}] {t} × {s}")
                img = analyzer.generate_image_cf(prompt, key_name, output_dir=lab_dir, overwrite=force, model=model)
                cells[(t, s)] = {"img_path": img, "prompt": prompt, "model": model}
        title = "FeelGoodNews Image Style Lab — Experiment A: Styles × Topics"
        subtitle = f"Model: {model} · Prompt length: Medium · 0 GPT tokens spent"
        out_html = os.path.join(output_root, "style_lab.html")

    elif experiment == "length":
        lengths = ["simple", "medium", "extended"]
        cols = [f"{s}__{l}" for s in styles for l in lengths]
        col_labels = {
            f"{s}__{l}": f"{LAB_STYLES[s]['label'].split('. ', 1)[-1]} ({l.title()})"
            for s in styles
            for l in lengths
        }
        total = len(topics) * len(cols)
        print(f"🧪 Style Lab [length] | {len(topics)} topics × {len(cols)} combos = {total} images | model={model} | GPT tokens=0")
        count = 0
        for t in topics:
            for s in styles:
                for l in lengths:
                    count += 1
                    col_key = f"{s}__{l}"
                    prompt = f"{BENCHMARK_TOPICS[t][l]}. {LAB_STYLES[s]['suffix']}."
                    key_name = f"len_{t}_{s}_{l}_{model.split('/')[-1]}"
                    print(f"[{count}/{total}] {t} × {s} ({l})")
                    img = analyzer.generate_image_cf(prompt, key_name, output_dir=lab_dir, overwrite=force, model=model)
                    cells[(t, col_key)] = {"img_path": img, "prompt": prompt, "model": model}
        title = "FeelGoodNews Image Style Lab — Experiment B: Prompt Length (Simple vs Medium vs Extended)"
        subtitle = f"Model: {model} · Styles: {', '.join(styles)} · 0 GPT tokens spent"
        out_html = os.path.join(output_root, "style_lab_length.html")

    elif experiment == "winners":
        lengths = ["simple", "medium", "extended"]
        cols = lengths
        col_labels = {
            "simple": "Simple (8–12 words)",
            "medium": "Medium (18–25 words)",
            "extended": "Extended (35–45 words)",
        }
        total = len(topics) * len(lengths)
        print(f"🧪 Style Lab [winners] | {len(topics)} topics × 3 lengths = {total} images | model={model} | GPT tokens=0")
        count = 0
        for t in topics:
            s = WINNING_STYLE_BY_TOPIC[t]
            for l in lengths:
                count += 1
                prompt = f"{BENCHMARK_TOPICS[t][l]}. {LAB_STYLES[s]['suffix']}."
                key_name = f"len_{t}_{s}_{l}_{model.split('/')[-1]}"
                print(f"[{count}/{total}] {t} ({s}) × {l}")
                img = analyzer.generate_image_cf(prompt, key_name, output_dir=lab_dir, overwrite=force, model=model)
                cells[(t, l)] = {"img_path": img, "prompt": prompt, "model": f"{s} · {model.split('/')[-1]}"}
        title = "FeelGoodNews Image Style Lab — Winning Styles × Prompt Length (Simple / Medium / Extended)"
        subtitle = f"Each row uses your picked winning style · Model: {model} · 0 GPT tokens spent"
        out_html = os.path.join(output_root, "style_lab_winners.html")

    elif experiment == "models":
        compare_models = [
            "@cf/black-forest-labs/flux-2-klein-4b",
            "@cf/leonardo/phoenix-1.0",
        ]
        cols = [f"{s}__{m.split('/')[-1]}" for s in styles for m in compare_models]
        col_labels = {
            f"{s}__{m.split('/')[-1]}": f"{LAB_STYLES[s]['label'].split('. ', 1)[-1]} ({m.split('/')[-1]})"
            for s in styles
            for m in compare_models
        }
        total = len(topics) * len(cols)
        print(f"🧪 Style Lab [models] | {len(topics)} topics × {len(cols)} combos = {total} images | GPT tokens=0")
        count = 0
        for t in topics:
            subject = BENCHMARK_TOPICS[t]["medium"]
            for s in styles:
                for m in compare_models:
                    count += 1
                    col_key = f"{s}__{m.split('/')[-1]}"
                    prompt = f"{subject}. {LAB_STYLES[s]['suffix']}."
                    key_name = f"cmp_{t}_{s}_{m.split('/')[-1]}"
                    print(f"[{count}/{total}] {t} × {s} [{m.split('/')[-1]}]")
                    img = analyzer.generate_image_cf(prompt, key_name, output_dir=lab_dir, overwrite=force, model=m)
                    cells[(t, col_key)] = {"img_path": img, "prompt": prompt, "model": m}
        title = "FeelGoodNews Image Style Lab — Experiment C: FLUX.2 klein 4B vs Leonardo Phoenix 1.0"
        subtitle = f"Phoenix uses native negative_prompt (anti extra wings/rotors/text) · 0 GPT tokens spent"
        out_html = os.path.join(output_root, "style_lab_models.html")
    else:
        raise ValueError(f"Unknown experiment: {experiment}")

    row_labels = {t: BENCHMARK_TOPICS[t]["label"] for t in topics}
    html_path = build_lab_html(title, subtitle, topics, row_labels, cols, col_labels, cells, out_html)
    print(f"\n✅ Open comparison matrix: {os.path.abspath(html_path)}")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPT-cost Image Style & Prompt Lab for FeelGoodNews.")
    parser.add_argument(
        "--experiment",
        choices=["styles", "length", "winners", "models"],
        default="styles",
        help="styles (5x6 matrix), winners (your 5 picked styles x 3 prompt lengths = 15 imgs), length, or models",
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        choices=list(BENCHMARK_TOPICS.keys()),
        default=list(BENCHMARK_TOPICS.keys()),
        help="Subset of benchmark topics to test",
    )
    parser.add_argument(
        "--styles",
        nargs="+",
        choices=list(LAB_STYLES.keys()),
        default=None,
        help="Subset of styles to test",
    )
    parser.add_argument(
        "--model",
        default="@cf/black-forest-labs/flux-2-klein-4b",
        help="Cloudflare image model for styles/length experiments",
    )
    parser.add_argument("--output-dir", default="staging_public", help="Staging root directory")
    parser.add_argument("--force", action="store_true", help="Regenerate cached PNGs")
    args = parser.parse_args()

    default_styles = (
        list(LAB_STYLES.keys())
        if args.experiment == "styles"
        else ["vintage_poster", "flat_vector"]
    )
    run_lab(
        experiment=args.experiment,
        topics=args.topics,
        styles=args.styles or default_styles,
        model=args.model,
        output_root=args.output_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()
