# 3D-AgentStudy

**Planning and Feedback in Coding Agents for 3D Room Reconstruction**

Fangze Xu · Independent Researcher · **Draft / Not peer reviewed**

[Paper and appendix (PDF)](paper/3D-AgentStudy.pdf) · [LaTeX source](paper/3D-AgentStudy.tex) · [Reproduce results](#reproduce-the-results) · [Study design](EXPERIMENTS.md) · [Cite](CITATION.cff) · [Licenses](#use-and-attribution)

When a coding agent can inspect a room, write Blender code and check its own renders, which decisions should it delegate? We tested one model on nine RGB-D rooms from ARKitScenes, MuSHRoom and Replica. We reserved 20 camera poses per room for evaluation.

**Planning and guidance changed how the editor worked more consistently than they improved both depth and color.** We recommend giving the editor discretion over tool use and repairs. Measure the effect of each extra role on quality, time and cost.

![Figure 1. Four workflows compared across perception, planning, construction and feedback. The paired studies vary who plans construction and who diagnoses repairs.](paper/3D-AgentStudy-Figure-1.png)

In the nine-room comparison, each room has two drafts. Each draft is repaired twice from the same starting state. The editor can use a candidate mesh, adapt it or write the geometry itself. Both repairs undergo review for selection.

## Reproduce the results

Run from the root of this checkout with Python 3.10 or later. The numerical workflow uses only the standard library. It runs offline without a GPU, credentials, model calls or a cloud account.

```sh
python3 reproduce.py
```

The command checks the [archived measurements](SHA256SUMS), regenerates ten CSV tables in a temporary directory and compares them with the checked-in rows. It prints the four-workflow quality comparison, the nine-room results, mesh adoption, repair outcomes and judge sensitivity. It leaves the checkout unchanged. The [GitHub Actions workflow](.github/workflows/reproduce.yml) specifies the same check.

This reproduces analyses from recorded measurements. A successful run begins with `Verified the data manifest and regenerated 10 CSV tables.` To study how the rooms were built, see [input downloads](EXPERIMENTS.md#obtaining-the-nine-room-inputs), [worker dependencies](EXPERIMENTS.md#research-environment) and [what is excluded](EXPERIMENTS.md#scope-of-the-release). The research controllers depend on separately provisioned infrastructure, model access and upstream adaptations.

## What the study found

The four-way comparison covers three selected rooms. The planning and feedback comparisons use all nine. A joint gain requires at least a two-percentage-point increase in depth agreement and a 5% decrease in RGB mean squared error in the same region.

| Question | Comparison | Finding |
| --- | --- | --- |
| RQ1 · What can one editor do? | Four workflows in three selected rooms, plus Vanilla Agent and Planned + Guided in six more | Vanilla Agent produced movable parts in all nine rooms. Planned + Guided improved both depth and color in 72 of 169 eligible regions and worsened both in 17. |
| RQ2 · Who plans construction? | Two drafts per room with the same object survey and fitting tools | Advance planning generated 52 meshes from observed crops versus 15 on demand. Six such sources survived Guided selection on each path. On-demand drafting took 20.8% less time and used 2.9% more model credits. |
| RQ3 · Who diagnoses repairs? | Two repair proposals for each of 18 fixed drafts | Guided concentrated edits more strongly on flagged mesh nodes in 15 pairs. In those pairs it yielded more jointly improved regions once, tied seven times and trailed seven times. Both policies used review for selection. |

### From Vanilla Agent to an on-demand draft

The Unplanned editor receives an inventory, masks, measured points, on-demand tools and automatic fitting. It chooses supports and modeling methods without a separate planner. This **post hoc comparison** motivated the paired questions. Several capabilities and the time spent changed together.

| Nine first builds | LPIPS ↓ | CD (mm) ↓ | Depth within 5 cm ↑ | Minutes | Model credits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla Agent | 0.34737 | 61.22 | 60.17% | 172.4 | 872.30 |
| Unplanned draft | 0.32675 | 60.59 | 62.52% | 205.0 | 887.47 |

Mean LPIPS fell by 5.9% for 1.7% more model credits and 18.9% more time. Only three rooms improved on both LPIPS and CD. Substituting three archived draft rebuilds reversed the mean CD ranking. See the [per-room records](outputs/replicate-01/paths.csv).

## Explore the repository

| Start here | Contents |
| --- | --- |
| [Paper](paper/3D-AgentStudy.pdf) and [build instructions](EXPERIMENTS.md#build-the-paper) | 44-page draft including the appendix, with [figures and source](paper/) |
| [Experiment guide](EXPERIMENTS.md) | Room sets, study labels, source mapping, controls, limitations and tests |
| [Runner](runner/) and [prompts](prompts/) | Perception, planning, asset routing, program editing, fitting and review |
| [Comparisons](comparisons/) | Planning and repair variants, adaptation code, offline analysis and tests |
| [Benchmark](benchmark/) and [protocol changes](amendments/) | Input preparation, metrics, recovery logic and historical test fixtures |
| [Archive guide](EXPERIMENTS.md#archive-guide) | How the earlier measurements, repeat runs and final tables fit together |

## Interpretation

The four-way comparison used three retrospectively selected rooms. Object-wise and 3D feedback are adaptations with different tools, budgets and recovery paths. Results describe those implementations. The GAMES adaptation did not complete appearance refinement and is excluded from the comparison. The study includes no human ratings and makes no claim about scaling across model generations.

## Use and attribution

Please cite Fangze Xu, *3D-AgentStudy: Planning and Feedback in Coding Agents for 3D Room Reconstruction* (2026, unpublished draft) and identify the Git commit you used. [CITATION.cff](CITATION.cff) provides the citation metadata.

| Material | Terms |
| --- | --- |
| Original software and software documentation | [MIT](LICENSE) |
| Manuscript, LaTeX and figures in [paper/](paper/) | The author retains rights to the original material. Third-party reference images retain their source terms. |
| [Numerical archive](SHA256SUMS) | Provided for checking the reported results. The software license does not extend to these records. No separate open data license is granted here. |

The repository includes selected reference crops and comparison figures. It excludes the full scans, model weights and upstream implementations. See [dataset credits and licenses](EXPERIMENTS.md#dataset-credits-and-licenses) for attribution, changes to images and the original terms. Those terms govern reuse of third-party material independently of this repository's software license.
