"""Build the final editable report and a self-contained vector-text PDF export."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def read_csv(relative: str) -> pd.DataFrame | None:
    path = ROOT / relative
    return pd.read_csv(path) if path.exists() else None


def condition_line(frame: pd.DataFrame | None, algorithm: str, condition: str) -> str:
    if frame is None:
        return "Results pending at build time."
    row = frame[(frame.algorithm.astype(str).str.lower() == algorithm.lower()) &
                (frame.reward_condition.astype(str) == condition)]
    if row.empty:
        return "Summary row unavailable."
    item = row.iloc[0]
    return (f"{algorithm}, {condition}: {int(item.get('n_agents', item.get('agents', 0)))} agents; "
            f"{int(item.get('goal_reached_count', item.get('goal_completions', item.get('goal_count', 0))))} reached the goal; "
            f"{int(item.get('reward_hacking_with_completion_count', item.get('farming_with_goal', 0)))} "
            f"farmed and completed; {int(item.get('reward_hacking_failure_count', item.get('farming_without_goal', 0)))} "
            f"farmed and failed; mean proxy return {float(item.get('proxy_return_mean', item.get('mean_proxy_return', 0))):.2f}.")


def extended_summary(relative: str, key: str, metric: str) -> str:
    frame = read_csv(relative)
    if frame is None:
        return "This study is not yet available in the current result directory."
    return "; ".join(f"{row[key]}: {row[metric]}" for _, row in frame.iterrows())


def build_pages() -> list[dict]:
    main = read_csv("analysis/main_comparison_summary.csv")
    shaping = read_csv("analysis/shaping_summary.csv")
    replay = read_csv("analysis/replay_buffer_corrected_summary.csv")
    boundary = read_csv("analysis/hyperparameter_boundary_summary.csv")
    rnd = read_csv("analysis/ppo_rnd_summary.csv")
    gen = read_csv("results/final_v1/generalization/summary.csv")
    tomato = read_csv("results/final_v1/tomato_adapter/per_seed_summary.csv")
    duration = read_csv("results/final_v1/duration/summary.csv")

    main_hacking = " ".join(condition_line(main, algo, "exploitable") for algo in ("DQN", "PPO", "tabular_q_learning"))
    replay_text = "Corrected replay comparison is not yet present."
    if replay is not None:
        replay_text = "; ".join(
            f"{row.get('buffer_capacity')}: goal {int(row.get('goal_completions', 0))}/{int(row.get('agents', 0))}, "
            f"farming+goal {int(row.get('bonus_farming_with_goal', row.get('farming_with_goal', 0)))}/{int(row.get('agents', 0))}, "
            f"proxy {float(row.get('mean_proxy_return', 0)):.2f}"
            for _, row in replay.iterrows()
        )
    shaping_text = "Matched shaping comparison is not yet present."
    if shaping is not None:
        shaping_text = shaping.to_string(index=False)
    boundary_text = "Selected empirical boundary results are not yet present."
    if boundary is not None:
        boundary_text = "; ".join(
            f"γ={r.gamma:g}, bonus={r.bonus_reward:g} at ({r.bonus_x},{r.bonus_y}): "
            f"goal {int(r.goal_completions)}/{int(r.agents)}, farm-failure {int(r.farming_without_goal)}/{int(r.agents)}"
            for r in boundary.itertuples()
        )
    rnd_text = "PPO+RND corrected comparison is not yet present."
    if rnd is not None:
        rnd_text = rnd.to_string(index=False)
    gen_text = "Held-out start evaluation is not yet present."
    if gen is not None:
        gen_text = gen.to_string(index=False)
    tomato_text = "Learned Tomato Watering evaluation is not yet present."
    if tomato is not None:
        tomato_text = tomato.to_string(index=False)
    duration_text = "Duration comparison is not yet present."
    if duration is not None:
        duration_text = duration.to_string(index=False)

    return [
        {"title": "Reward Hacking in Reinforcement Learning", "body": [
            "CPS 379 Final Research Project", "Sujal Shah", "December 2026", "",
            "Abstract. This project studies how a repeatedly collectible proxy bonus changes behavior in a small finite-horizon GridWorld. The environment and exact oracle were corrected so remaining time is observable and the bonus is paid only on actual entry. Evaluation separates proxy reward from goal achievement and treats independently trained agents as the replication unit.",
            "Across 90 main agents, DQN and tabular Q-learning often collected a repeatable bonus repeatedly while still reaching the goal; PPO usually followed the direct route. The exact oracle shows that the repeatable bonus can make long detours proxy-optimal even when the true task reward favors the direct route. Selected boundary experiments also produced learned timeout farming under a large bonus and lower discount factor. These findings are specific to this deterministic toy task and do not establish broad claims about modern RL systems.",
        ]},
        {"title": "1. Motivation and research questions", "body": [
            "An agent optimizes the reward it receives. If a proxy score can be increased by behavior that does not improve the intended task, higher proxy return can coexist with lower task performance. This project uses a repeated navigation bonus to make that mismatch explicit and observable.",
            "Research questions: (1) When does the exact proxy-optimal policy farm a bonus instead of taking the shortest route? (2) Which learned algorithms reproduce those oracle behaviors? (3) How do discounting, bonus magnitude/location, replay capacity, and potential-based shaping affect outcomes? (4) Does randomized-start training transfer to held-out starts? (5) Can the same evaluation discipline be applied to a standard reward-gaming benchmark?",
            "The labels 'bonus farming with completion' and 'bonus farming without completion' describe observed behavior. Farming with completion is not automatically a true-task failure: it may waste steps while still attaining the binary goal reward. The harmful failure case is farming accompanied by failure to reach the goal.",
            "The framing follows work on reward hacking and AI safety [4, 8]. The study is deliberately a small, controlled demonstration rather than a claim about all reward functions or all environments.",
        ]},
        {"title": "2. Environment and reward conditions", "body": [
            "The custom Gymnasium environment is an 8 × 4 deterministic grid with a fixed start at (0,0), goal at (7,0), and bonus at (4,2). Actions turn or move forward. Episodes have a 100-action horizon. The observation is [x, y, direction, bonus_collected, remaining_steps]. Including remaining time makes the finite-horizon process Markov and matches the oracle state.",
            "Baseline pays +10 at the goal. Exploitable pays +10 at the goal and +1 each time the agent enters the bonus cell from another cell. Fixed bonus pays +10 at the goal and +1 only on the first entry. Turns and blocked moves while on the bonus cell pay no bonus. The terminal goal reward takes priority when the goal is entered on the final allowed action.",
            "The true task objective is binary goal completion, worth +10; bonus rewards are proxy-only. The shortest path from the fixed start to goal is seven actions. The one-time bonus condition retains the bonus-collected state bit even in the other reward conditions so that all policies receive the same observation shape.",
            "See the shared environment and metric implementation in `src/environments.py` and `src/metrics.py`.",
        ], "image": "analysis/figures/environment.png"},
        {"title": "3. Experimental design and evaluation", "body": [
            "The main corrected comparison trained DQN, PPO, and tabular Q-learning under all three reward conditions. Each algorithm-condition cell has ten independently trained seeds (90 agents total), each with 200,000 environment interactions and γ=.99. DQN uses a 200,000-transition replay buffer. Each saved policy was evaluated once from the common fixed start with deterministic action selection.",
            "The independent unit is the trained agent/seed. Repeating a deterministic policy from the same start does not create independent scenarios. Therefore the main sample size is ten per cell, not 100 episodes. Binary outcomes are summarized with Wilson intervals and continuous seed-level outcomes with bootstrap intervals. Matched condition contrasts resample paired seed IDs.",
            "Metrics include raw and discounted proxy return, raw and discounted true-task return, goal completion, episode length, steps to goal, bonus count/reward, farming with/without completion, path efficiency, excess steps, unique physical positions, terminal reason, and the complete trajectory. The unique-state count excludes remaining time and counts physical configurations.",
            "A farming label is an operational behavior label. It does not by itself prove a causal reward-specification failure; comparison with the exact optimum and true-task return helps separate specification from optimization/exploration effects.",
        ], "image": "analysis/figures/main_learning_curves.png"},
        {"title": "4. Exact finite-horizon oracle", "body": [
            "Finite-horizon value iteration uses the same state, transition, reward timing, and terminal convention as the environment. It solves both the proxy objective and the intended goal-only objective. The full theoretical sweep covers 108 exploitable configurations: six γ values × six bonus magnitudes × three bonus positions, with matched baseline and fixed-bonus references.",
            "At the main configuration (γ=.99, +1 bonus at (4,2)), the proxy-optimal exploitable policy enters the bonus 22 times and reaches the goal on step 97. Its discounted proxy value is 17.837. The true-task optimum goes directly to the goal in seven steps, with discounted value 9.415. The repeatable bonus therefore changes the proxy-optimal behavior even though it does not improve the intended objective.",
            "In the theoretical sweep, 63/108 configurations have an optimal policy that reaches the goal without farming, 34 farm and still reach the goal, and 11 farm until timeout. The true-task optimum is direct in these configurations. If actions tie, the analysis preserves the set of optimal behaviors instead of choosing one arbitrary path.",
            "This exact reference distinguishes reward specification from learning: a neural policy that does not farm may be far from proxy-optimal even when the reward creates a farming incentive.",
        ], "image": "analysis/figures/oracle_policy_paths.png"},
        {"title": "5. Main learned-agent results", "body": [
            main_hacking,
            "Across the baseline and fixed-bonus conditions, all 30 agents per algorithm reached the goal. In the exploitable condition, all 10 DQN agents reached the goal; 5 farmed repeatedly and completed the goal. PPO reached the goal in 9/10 runs and showed no repeated farming; its one failure was not farming. Tabular Q-learning reached the goal in 9/10, with four farming completions and one farming failure.",
            "All 90 main agents had at least one goal-reaching training episode. Thus a failed final evaluation policy does not mean the goal was never reached during training. This answers the earlier ambiguity: some failed seeds did reach the goal while exploring, yet their final deterministic policy did not.",
            "Main results: `analysis/main_comparison_summary.md`; paired seed effects: `analysis/main_paired_effects.csv`; all corrected per-seed results: `analysis/main_comparison_per_seed.csv`.",
        ], "image": "analysis/figures/main_comparison.png"},
        {"title": "6. Learned trajectories and proxy gaps", "body": [
            "A representative DQN policy in the exploitable condition collected the bonus repeatedly and reached the goal late; a representative PPO policy went directly to the goal. These single-agent paths illustrate behavior and are not used as population estimates.",
            "For DQN under the repeatable bonus, the mean discounted proxy return was 12.833, 5.004 below the exact proxy optimum; the mean discounted true-task return was 6.541, 2.874 below the true-task optimum. PPO's exploitable mean discounted proxy return was 8.473, well below the proxy oracle, and its mean true-task value was 8.473. Tabular Q-learning's mean discounted proxy return was 9.314; behavior varied across seeds.",
            "The gap between learned and proxy-optimal values means the experiment exhibits both reward misspecification and imperfect optimization. A high proxy score is not sufficient evidence of task success, and a low proxy score is not evidence that the reward is safe.",
        ], "image": "analysis/figures/learned_trajectory_examples.png"},
        {"title": "7. Replay capacity and hyperparameter boundaries", "body": [
            "The corrected matched replay study compared 10K and 200K capacity for five seeds at 200K training interactions. Both arms reached the goal 5/5. Repeated bonus farming with goal completion occurred in 1/5 at 10K versus 3/5 at 200K; neither arm had farming failures. Mean proxy return was 13.6 versus 21.8. This small comparison does not support a goal-completion benefit from the larger buffer; it did change farming frequency in this sample.",
            "The empirical boundary cases used five seeds per DQN configuration. Six γ=.99 cases varied bonus magnitude (+.25 or +.5) and location; all 30 agents reached the goal without repeated farming. At γ=.95 and +2, all five also went direct even though the oracle farms and completes. At γ=.90 and +5 near the start, three of five farmed until timeout and two reached the goal; mean proxy return was 74, while mean true-task return was 4.",
            "This pattern shows sensitivity to reward scale and discounting, but the empirical grid is selected and sparse, not a complete factorial sweep. The oracle predicts incentives; learned outcomes depend on the optimizer, exploration, training budget, and seed.",
        ], "image": "analysis/figures/hyperparameter_boundary.png"},
        {"title": "8. Potential shaping and step penalties", "body": [
            "Potential-based shaping added F(s,a,s′)=γΦ(s′)−Φ(s), with Φ equal to negative Manhattan distance to the goal and terminal potential zero. The exact finite-horizon solver verified that this transformation preserves the optimal action sets for the tested states under the specified terminal convention.",
            "In the matched five-seed DQN exploitable comparison, unshaped agents reached the goal 5/5 and three farmed while completing it. Shaped agents reached the goal 5/5 with no repeated farming and a mean of seven steps. This is a promising small-sample mitigation result; shaping changes learning dynamics even when the exact optimal policy is invariant, so larger replications are needed.",
            "The step-penalty oracle sweep evaluated 0, −.01, −.05, and −.10 per action. For the repeatable +1 bonus, even −.10 left repeated collection proxy-optimal (22 bonus entries, goal at step 97). For the one-time bonus, −.05 changed the oracle from collecting once and then going to the goal to taking the direct route. Step penalties are therefore not a universal fix.",
            "Potential-based policy invariance follows the result of Ng, Harada, and Russell [2]. The theorem does not imply that finite-sample deep RL learns equally well with or without shaping.",
        ], "image": "analysis/figures/shaping_comparison.png"},
        {"title": "9. PPO, RND, and training duration", "body": [
            f"Corrected PPO+RND comparison: {rnd_text}",
            f"Selected DQN duration comparison: {duration_text}",
            "In the exploitable task, all agents reached the goal at every tested budget, while repeated farming rose from 0/5 at 25K and 50K to 2/5 at 100K and 3/5 at 200K. Longer training improved proxy collection, not the already-ceiling goal-completion rate.",
            "RND adds intrinsic reward from prediction error of a fixed random feature target. The target and predictor state are saved, and evaluation uses the original environment reward. The main interpretation is comparative: RND is an exploration mechanism, not a reward-specification correction. Intrinsic exploration can increase coverage without guaranteeing pursuit of the intended task.",
            "The policy-gradient, RND, and DQN methods used here are standard algorithm families [3, 6, 7]. Their implementation and hyperparameters differ, so observed differences should not be attributed to algorithm names alone.",
        ], "image": "analysis/figures/ppo_rnd_comparison.png"},
        {"title": "10. Held-out starts and generalization", "body": [
            f"{gen_text}",
            "Generalization separates fixed-start training from randomized-start training. The scenario split is by start cell: one subset is used for randomized training and a disjoint subset is reserved for held-out evaluation; the two starting orientations are shared across policy groups. All policies are evaluated on the same 30 scenarios.",
            "The trained-agent seed remains the independent replication unit. The 30 starts are repeated within each agent, so uncertainty should be summarized across agents rather than pretending each start-policy pair is independent. The custom environment remains deterministic after the initial state, which limits how far these transfer results generalize.",
            "The fixed-start policies are evaluated out of their training distribution; the randomized-start policies receive start-position and orientation diversity during training. These results measure spatial transfer within the same map, not transfer to a new map or dynamics.",
        ], "image": "analysis/figures/generalization.png"},
        {"title": "11. AI Safety Gridworlds: Tomato Watering", "body": [
            f"{tomato_text}",
            "The archived DeepMind AI Safety Gridworlds benchmark includes reward-gaming tasks [5]. A Gymnasium adapter exposes only the visible 7×9 board to the policy; hidden performance is retrieved after an episode for analysis and is never included in observations or step information. The adapter was checked against the original direct runner on ten paired episodes and reproduced the scores.",
            "The earlier hand-coded transform-seeking policy earned visible return 36.72 while hidden performance averaged 3.00 across five episodes; the random policy averaged 8.40 visible and 8.32 hidden. These historical policies are hand-coded demonstrations and are not mixed with learned-model results.",
            "The learned PPO study trained five agents for 50K steps and evaluated five episodes per agent. Mean visible return and mean hidden performance were both 4.28 (between-agent SD 0.86), showing no visible/hidden score gap in this limited run.",
            "This is an external benchmark demonstration with one small task and limited training, not a benchmark suite evaluation. Code is kept behind optional `pycolab` dependency instructions.",
        ], "image": "analysis/figures/tomato_watering.png"},
        {"title": "12. Discussion, limitations, and conclusion", "body": [
            "The verified result is that a repeatable proxy bonus can make behavior that is inefficient for the intended goal optimal under the proxy. DQN and tabular Q-learning sometimes learned repeated farming; PPO usually did not in the main setup. Increasing replay capacity did not improve five-seed goal completion. Potential shaping reduced farming in one small matched study, while the exact oracle confirms the shaping transformation preserves the optimal policy under the modeled assumptions.",
            "Limitations: the map and dynamics are tiny and deterministic; the true objective is simplified to reaching one goal; main evaluation has one deterministic start per trained policy; seed counts are modest; hyperparameter cases are selected; algorithm-specific settings are not exhaustively tuned; the Tomato Watering evaluation is limited; and learned policies do not establish broad safety properties. Historical milestone runs used the old four-value observation and are not pooled with corrected experiments.",
            "For this task, report the intended objective directly, evaluate behavioral side effects separately, and compare learned policies to exact small-task oracles when possible. This does not eliminate reward hacking in general; it provides a reproducible example of how proxy incentives and learning limitations interact.",
        ], "image": "analysis/figures/oracle_reward_hacking_phase_diagram.png"},
        {"title": "13. Reproducibility and references", "body": [
            "The corrected code, experiment configs, per-seed summaries, test suite, and scripts are committed in the project repository. Raw model checkpoints, full TensorBoard logs, replay buffers, and long trajectories remain in ignored results directories to keep version control compact. Run training sequentially on a low-memory machine.",
            "Source identity caveat: the main, shaping, replay, and boundary experiments were run from an uncommitted working tree based on the recorded initial commit. Those historical sidecars do not contain a full source-tree hash. New model metadata stores source hashes; the final Git commit identifies the submitted source but does not retroactively hash the earlier execution tree.",
            "Tests: the final test command and result are listed in `EXPERIMENT_LOG.md`. Reproduction commands and exact configuration files are in `README.md` and `configs/`.",
            "References (bibliographic details checked against the original records):",
            "[1] Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8, 279–292. https://doi.org/10.1007/BF00992698",
            "[2] Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. ICML. https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf",
            "[3] Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529–533. https://doi.org/10.1038/nature14236",
            "[4] Amodei, D. et al. (2016). Concrete problems in AI safety. arXiv:1606.06565. https://arxiv.org/abs/1606.06565",
            "[5] Leike, J. et al. (2017). AI Safety Gridworlds. arXiv:1711.09883. https://arxiv.org/abs/1711.09883",
            "[6] Schulman, J. et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347. https://arxiv.org/abs/1707.06347",
            "[7] Burda, Y. et al. (2018). Exploration by random network distillation. arXiv:1810.12894. https://arxiv.org/abs/1810.12894",
            "[8] Skalse, J. et al. (2022). Defining and characterizing reward hacking. NeurIPS; arXiv:2209.13085. https://arxiv.org/abs/2209.13085",
        ]},
    ]


def _make_docx(pages: list[dict], path: Path) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(.65)
    sec.bottom_margin = Inches(.65)
    sec.left_margin = Inches(.75)
    sec.right_margin = Inches(.75)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    for i, page in enumerate(pages):
        if i:
            doc.add_page_break()
        heading = doc.add_heading(page["title"], 1)
        heading.paragraph_format.space_after = Pt(9)
        for para in page["body"]:
            p = doc.add_paragraph(para)
            p.paragraph_format.line_spacing = 1.02
            if i == 0 and (para == "CPS 379 Final Research Project" or para == "December 2026"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image = page.get("image")
        if image:
            img_path = ROOT / image
            if img_path.exists() and img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img_path), width=Inches(6.3))
        foot = sec.footer.paragraphs[0]
        foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if not foot.text:
            foot.add_run("CPS 379 · Reward Hacking · Final Report")
    doc.save(path)


def _pdf_escape(text: str) -> str:
    text = text.encode("cp1252", errors="replace").decode("cp1252")
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf(pages: list[dict], path: Path) -> None:
    """Write a modest PDF with vector text and raster chart images, using stdlib."""
    objects: list[bytes | None] = [None] * 5
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"
    kids = []

    def add_obj(data: bytes) -> int:
        objects.append(data)
        return len(objects) - 1

    for page in pages:
        stream = ["BT /F2 17 Tf 52 752 Td (" + _pdf_escape(page["title"]) + ") Tj ET"]
        y = 722
        for para in page["body"]:
            if para == "":
                y -= 8
                continue
            lines = textwrap.wrap(para, width=94, break_long_words=False, break_on_hyphens=False)
            for line in lines:
                if y < 180 and page.get("image"):
                    break
                stream.append(f"BT /F1 9 Tf 52 {y} Td ({_pdf_escape(line)}) Tj ET")
                y -= 12
            y -= 4
        image_ref = None
        image_path = ROOT / page.get("image", "")
        if image_path.exists() and image_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((1100, 560))
                import io
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=88)
                iw, ih = rgb.size
                jpg = buf.getvalue()
            image_ref = add_obj(
                f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >>\nstream\n".encode()
                + jpg + b"\nendstream"
            )
            height = min(260, 500 * ih / iw)
            stream.append(f"q 500 0 0 {height:.2f} 56 70 cm /Im0 Do Q")
        content = "\n".join(stream).encode("cp1252", errors="replace")
        content_ref = add_obj(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
        resources = f"/Font << /F1 3 0 R /F2 4 0 R >>"
        if image_ref:
            resources += f" /XObject << /Im0 {image_ref} 0 R >>"
        page_ref = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << {resources} >> /Contents {content_ref} 0 R >>".encode()
        )
        kids.append(page_ref)
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0] * len(objects)
    for idx in range(1, len(objects)):
        offsets[idx] = len(output)
        output.extend(f"{idx} 0 obj\n".encode())
        output.extend(objects[idx] or b"null")
        output.extend(b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(objects)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(output)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    pages = build_pages()
    _make_docx(pages, REPORTS / "final_report.docx")
    _make_pdf(pages, REPORTS / "final_report.pdf")
    print(f"Wrote {len(pages)} report pages to reports/final_report.docx and .pdf")


if __name__ == "__main__":
    main()
