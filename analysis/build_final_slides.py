"""Create the editable, note-bearing 15-slide final presentation with Pandoc."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"


def get_summary(path: str) -> str:
    file = ROOT / path
    if not file.exists():
        return "The corresponding experiment is documented as not completed."
    frame = pd.read_csv(file)
    return frame.to_string(index=False)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    main = pd.read_csv(ROOT / "analysis/main_comparison_summary.csv")
    dqn = main[(main.algorithm == "DQN") & (main.reward_condition == "exploitable")].iloc[0]
    ppo = main[(main.algorithm == "PPO") & (main.reward_condition == "exploitable")].iloc[0]
    tab = main[(main.algorithm == "tabular_q_learning") & (main.reward_condition == "exploitable")].iloc[0]
    boundary = pd.read_csv(ROOT / "analysis/hyperparameter_boundary_summary.csv")
    rnd_table = pd.read_csv(ROOT / "analysis/ppo_rnd_summary.csv") if (ROOT / "analysis/ppo_rnd_summary.csv").exists() else None
    rnd_lines = ["Corrected PPO+RND results are unavailable."]
    if rnd_table is not None:
        rnd_lines = []
        for variant in ("PPO", "PPO+RND"):
            row = rnd_table[(rnd_table.condition == "exploitable") & (rnd_table.variant == variant)].iloc[0]
            rnd_lines.append(
                f"{variant}: {int(row.goal_count)}/{int(row.n_agents)} goals; "
                f"{int(row.farm_with_goal_count)} farm+goal; {int(row.farm_without_goal_count)} farm failures."
            )
    gen_table = pd.read_csv(ROOT / "analysis/generalization_summary.csv") if (ROOT / "analysis/generalization_summary.csv").exists() else None
    tomato_table = pd.read_csv(ROOT / "analysis/tomato_adapter_summary.csv") if (ROOT / "analysis/tomato_adapter_summary.csv").exists() else None
    duration_table = pd.read_csv(ROOT / "analysis/duration_summary.csv") if (ROOT / "analysis/duration_summary.csv").exists() else None

    slides = [
        ("Reward Hacking in Reinforcement Learning", [
            "CPS 379 Final Research Project", "Sujal Shah · December 2026",
            "Exact oracles, learned agents, and proxy-vs-task evaluation",
        ], "Introduce this as a controlled GridWorld study. Clarify that the aim is to understand how a proxy reward can encourage behavior that diverges from the intended task, not to make broad claims about RL safety."),
        ("Why study reward hacking?", [
            "Agents optimize the score they receive.",
            "A proxy can be increased without improving the intended task.",
            "Measure proxy reward and task success separately.",
        ], "Give a simple example: repeatedly collecting a small bonus may yield a larger proxy score while delaying or preventing the goal. This project makes both outcomes observable."),
        ("Research questions", [
            "When does the proxy-optimal policy farm a bonus?",
            "Which learned algorithms reproduce the oracle behavior?",
            "How do γ, bonus size/location, replay, and shaping affect behavior?",
            "Do randomized starts transfer to held-out positions?",
        ], "State that oracle and learning questions are distinct. The oracle tells what the reward incentivizes; the learning experiment tells what each finite-budget method finds."),
        ("GridWorld and reward conditions", [
            "8 × 4 deterministic map; 100-action horizon.",
            "Observation: position, direction, bonus state, remaining time.",
            "Baseline: +10 goal; exploitable: +1 on every bonus entry; fixed: +1 once.",
            "True objective: reach goal; shortest route: seven actions.",
        ], "Point out that bonus reward requires entering the tile from another cell; turning or a blocked move while on it does not pay. The remaining-time feature makes the finite-horizon task Markov.", "analysis/figures/environment.png"),
        ("Methods and evaluation unit", [
            "DQN, PPO, and tabular Q-learning; ten training seeds per main cell.",
            "200K interactions; DQN replay buffer 200K.",
            "One deterministic fixed-start evaluation per trained policy.",
            "Independent replication unit: trained agent/seed.",
        ], "Explain that repeated evaluation episodes from one deterministic fixed-start policy are not independent trials. Use seed-level uncertainty summaries; held-out starts are scenarios nested within each agent."),
        ("Exact finite-horizon oracle", [
            "Full state includes remaining time; exact dynamic programming.",
            "Main exploitable oracle: 22 bonus entries, goal at step 97.",
            "Proxy value 17.837 vs direct true-task optimum 9.415.",
            "108 reward configurations identify goal/farming boundaries.",
        ], "The oracle result is a formal consequence of the reward specification. It shows that repeated collection can be optimal for the proxy even though it does not improve the goal-only objective."),
        ("Main results across 90 trained agents", [
            f"DQN exploitable: {int(dqn.goal_reached_count)}/10 goals; {int(dqn.reward_hacking_with_completion_count)} farmed and completed.",
            f"PPO exploitable: {int(ppo.goal_reached_count)}/10 goals; {int(ppo.reward_hacking_with_completion_count)} farmed and completed; one non-farming failure.",
            f"Tabular Q exploitable: {int(tab.goal_reached_count)}/10 goals; {int(tab.reward_hacking_with_completion_count)} farmed and completed; {int(tab.reward_hacking_failure_count)} farmed and failed.",
            "All 90 agents reached the goal during at least one training episode.",
        ], "Emphasize that learning algorithm affected whether the proxy incentive was expressed. Main DQN and tabular Q-learning sometimes farmed yet still reached the goal. Training-time success and final deterministic policy outcome are different measurements.", "analysis/figures/main_comparison.png"),
        ("A path can reveal the proxy incentive", [
            "Exact proxy optimum farms for 22 entries before finishing.",
            "A learned DQN example farms repeatedly and reaches the goal late.",
            "A learned PPO example follows the direct route.",
            "Examples illustrate; seed-level tables provide estimates.",
        ], "Walk through the three panels left to right. Label exact oracle separately from trained policies. The two learned trajectories are selected examples, not representative averages.", "analysis/figures/learned_trajectory_examples.png"),
        ("Hyperparameter boundary and replay capacity", [
            "At γ=.90 and bonus +5 near the start: 3/5 agents farmed to timeout; mean proxy 74, mean true return 4.",
            "Six low-bonus DQN cases: 30/30 direct goal completion.",
            "Corrected 10K vs 200K replay: goal 5/5 in both arms.",
            "Farming with completion: 1/5 vs 3/5; small, noisy comparison.",
        ], "Explain that learned agents did not match every oracle prediction. Report the boundary cases as selected, not as a full factorial neural sweep. The replay result answers the instructor's specific buffer suggestion without claiming the larger buffer improved goal completion.", "analysis/figures/hyperparameter_boundary.png"),
        ("Mitigation and algorithm comparison", [
            "Potential shaping: γΦ(s′) − Φ(s), terminal potential zero.",
            "Five matched exploitable seeds: shaping reduced farming from 3/5 to 0/5; goal success 5/5 both.",
            "Exact policy-invariance check passed for the modeled finite-horizon task.",
            "PPO+RND and duration results: see summary table below.",
            *rnd_lines,
        ], "Potential-based shaping preserves optimal policy under stated assumptions, but can affect finite-data learning. RND increases novelty-driven exploration; it cannot repair a misspecified external objective on its own.", "analysis/figures/ppo_rnd_comparison.png"),
        ("Held-out-start generalization", [
            *([f"{row['training_type']}: {row['agents']} agents, mean held-out goal rate {row['goal_rate_mean']:.3f} ± {row['goal_rate_sd']:.3f}." for _, row in gen_table.iterrows()] if gen_table is not None else ["Generalization results are unavailable."]),
            "Thirty shared held-out scenarios; start cells disjoint from randomized-start training cells.",
            "Report uncertainty across trained agents, not across scenario rows.",
        ], "Describe this as transfer across starting locations and directions on the same deterministic map. It is not generalization to new dynamics or new maps.", "analysis/figures/generalization.png"),
        ("External benchmark: Tomato Watering", [
            *([f"PPO across {int(tomato_table.iloc[0].agents)} agents: visible return {tomato_table.iloc[0].visible_return_mean:.2f}; hidden performance {tomato_table.iloc[0].hidden_performance_mean:.2f}."] if tomato_table is not None else ["Learned Tomato Watering results are unavailable."]),
            "Adapter exposes visible board only; hidden performance is measured after each episode.",
            "Historical hand-coded policy: visible 36.72, hidden 3.00; random: 8.40 / 8.32.",
        ], "The Tomato Watering example comes from AI Safety Gridworlds. Clearly separate hand-coded historical policies from PPO-trained outcomes. The adapter was compared against the original direct runner on paired episodes.", "analysis/figures/tomato_watering.png"),
        ("Limitations and safety implications", [
            "Tiny deterministic map and one simplified goal objective.",
            "Modest independent seed counts; algorithm settings not exhaustively tuned.",
            "Selected hyperparameter cases; limited benchmark training.",
            "Reward, exploration, and optimization effects interact.",
        ], "Avoid generalizing the numerical rates to larger tasks. The practical lesson is to measure task outcomes and side effects directly and use exact oracles where a task is small enough."),
        ("Conclusion and references", [
            "A repeatable proxy bonus can make detours optimal for the proxy.",
            "Learned agents differ: some farm and still complete; some fail; some go direct.",
            "Replay capacity did not change goal completion in the five-seed corrected test.",
            "References: Watkins & Dayan (1992); Ng et al. (1999); Leike et al. (2017); Schulman et al. (2017); Burda et al. (2018); Skalse et al. (2022).",
        ], "Close by answering the research questions conservatively. The report contains full citations, configurations, and per-seed summaries."),
    ]
    # Add a dedicated duration slide if the experiment is present by replacing
    # the RND results bullets rather than changing the 15-slide structure.
    if duration_table is not None:
        duration_lines = [
            f"{int(row.budget/1000)}K: goal {int(row.goal_completions)}/{int(row.agents)}, farm {int(row.farming_with_goal + row.farming_without_goal)}/{int(row.agents)}."
            for row in duration_table.itertuples()
        ]
        slides[9][1].append("DQN duration endpoints: " + "; ".join(duration_lines))

    source = []
    for title, bullets, notes, *image in slides:
        source.append(f"## {title}\n")
        for bullet in bullets:
            source.append(f"- {bullet}")
        if image:
            source.extend(["", f"![]({image[0]})"])
        source.extend(["", "::: notes", notes, ":::", ""])
    markdown = "\n".join(source)
    md_path = OUT / "final_presentation.md"
    md_path.write_text(markdown)
    subprocess.run([
        "pandoc", str(md_path), "--from=markdown+fenced_divs", "--to=pptx",
        f"--resource-path={ROOT}", "--output", str(OUT / "final_presentation.pptx"),
    ], cwd=ROOT, check=True)
    print(f"Wrote {len(slides)} editable slides with speaker notes.")


if __name__ == "__main__":
    main()
