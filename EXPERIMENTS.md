# Experiment guide

[Overview](README.md) · [Paper and appendix (draft PDF)](paper/3D-AgentStudy.pdf) · [Offline entry point](reproduce.py) · [Archive guide](#archive-guide) · [Dataset credits](#dataset-credits-and-licenses) · [Downloads](#obtaining-the-nine-room-inputs) · [Environment](#research-environment)

## Which data support each claim?

| Evidence | Source | Interpretation |
| --- | --- | --- |
| Table 3, four workflows | [Set A measurements](measurements/) | Depth agreement and LPIPS average 20 held-out poses. CD and F1 use each room's combined visible surface. Average rooms equally. |
| Table 6, candidate adoption | [Mesh traces](asset-traces.csv) | A source counts once per output if at least one triangle matched. Keep the 17 meshes from Atlas views separate from meshes generated from observed crops. |
| Table 7 and Table S12 | [Standalone paths](outputs/replicate-01/paths.csv) | Select round 1 and pair by room. Average quality, sum minutes and credits. Each path includes its own shared stages. Summing paths would double-count shared work. |
| Regional gain and loss counts | [Paired regions](outputs/object-audit-nine/paired.csv) and [local effects](outputs/replicate-01/local-effects.csv) | A joint gain requires depth agreement to rise by at least 2 percentage points and RGB MSE to fall by at least 5%. These exploratory counts weight eligible regions equally. |
| Targeting and acceptance | [Proposals](outputs/replicate-01/targets.csv) and the `decision` column in [paths](outputs/replicate-01/paths.csv) | Compare the share of flagged mesh nodes edited with the share of unflagged nodes edited. A rejected proposal still counts as work. Its selected output is the draft. [Additional decision records](outputs/replicate-01/decisions.csv) detail the retrospective B branch and repeats. |
| Repeat and view sensitivity | [Replacement analysis](outputs/replicate-01/replacement.csv) and [per-view evidence](outputs/object-audit-nine/views.csv) | Repeats reuse rooms. Different views of one object are correlated. |
| Judge consistency | [Review records](judge-consistency.json) and [analysis](judge_consistency.py) | Repeated scores for 15 frozen packets in set A. One invalid response left 14 complete triples. Averaging scores is a sensitivity check. The original single-review selections remain primary. |

### Rooms and labels

| Set | ARKitScenes | MuSHRoom | Replica |
| --- | --- | --- | --- |
| A | 42444953 | Honka | room1 |
| B | 47430023 | Coffee Room | room0 |
| C | 48018375, 41069021 | Olohuone | — |

The first round contains nine rooms × seven paths. Round 2 includes fresh builds in C and repeated repairs on frozen planned drafts in Honka, room0 and room1. The three frozen drafts were chosen for large first-round differences. The study uses 169 eligible regions, not 169 independent rooms or a complete object census.

| CSV code | Study label | What the editor receives |
| --- | --- | --- |
| V | Vanilla Agent | Input views, depth and poses. One editor checks its own code. |
| P | Planned draft | Shared survey, an explicit plan and advance asset preparation |
| N | Unplanned draft | Shared survey and fitting, with tools requested while coding |
| G / S | Planned + Guided / Planned + Self | Same planned draft, two repair policies |
| B / U | Unplanned + Guided / Unplanned + Self | Same unplanned draft, two repair policies |

Older files use “3DHome Draft” for P and “3DHome Final” for G. The original CSV labels and the historical filenames in the implementation are preserved. In `paired.csv`, select `3DHome · Guided` versus `Vanilla Agent` for RQ1 and `规划初稿` versus `无规划初稿` for RQ2. Each comparison contains 169 distinct room and region pairs. For the post hoc comparison, match N and V by room. To reproduce the asymmetric rebuild check, replace only the three available N rows with round 2 and keep the original V rows.

## Archive guide

Start with [the consolidated paths](outputs/replicate-01/paths.csv). Use round 1 for the nine-room comparison and round 2 for sensitivity checks. The earlier folders contain some of the same runs. Adding their rows to the consolidated table would count those runs twice.

| Stage | Records | How they are used |
| --- | --- | --- |
| Three-room comparison | [Set A](measurements/) and [3D feedback costs](3d-feedback-usage.json) | The four workflows, supplementary controls and recovery costs |
| Six rooms, then nine | [First six repairs](outputs/self-six-01/usage.csv) and [expanded study](outputs/expand-02/) | Original path scores, review costs and edit targets for the first round |
| Local measurements | [Object audit](outputs/object-audit-nine/) and [asset traces](asset-traces.csv) | Regional scores, view selection, object matches and retained asset sources |
| Matched repairs and repeats | [Per-room records](outputs/replicate-01/records/) | `data` and `conf` verify the original measurements. `frozen` records reuse existing drafts. `fresh` records cover three new builds. |
| Consolidated results | [Ten CSV tables](outputs/replicate-01/) and [diagnostic sample](outputs/replicate-01/sample.json) | The tables combine the earlier records with the additional runs. The sample supports the three-view check. No human ratings were collected. |
| Judge sensitivity | [Review scores](judge-consistency.json) and [paired measurements](paired-evidence.json) | Repeated reviews and alternative selections on the original three rooms |

The [checksum manifest](SHA256SUMS) covers 85 files, including the expected tables. Keep the original filenames and paths when copying the archive. The [benchmark registrations](benchmark/candidate-inputs.json) and [recovery records](amendments/) preserve earlier protocols and failure cases for controller tests. They do not add rooms to the study.

## Trace an editor decision

1. [The runner](runner/run.py) checks disjoint input and evaluation views. [Segmentation](runner/segment.py) and [lifting](runner/lift.py) support the object survey.
2. [Planning and routing](runner/routing.py) prepare candidates. [The on-demand path](comparisons/no_explicit_planner.py) lets the editor request a batch while coding. The editor can import a mesh, reuse parts or write geometry itself.
3. [Fitting](runner/fit/) and [contact checks](runner/contacts.py) precede the frozen draft. Inspect the [review procedure](runner/critique.py) and [repair packet](runner/refine_room.py) to see how measured views enter a review.
4. [Guided](comparisons/v9_arm.py) receives critique and prioritizes cited views. [Self](comparisons/self_refinement.py) diagnoses independently. [Unplanned repair](comparisons/unplanned_repair.py) and [matched replays](comparisons/replicate.py) cover the other cells. Both editors can inspect all ten pairs. Only planned repairs have access to Atlas candidates.
5. [Measurement](comparisons/replicate_measure.py) records proposals and selected outputs separately. [Regional verification](comparisons/verify_objects.py) checks mesh correspondences, boxes and view eligibility. [Table construction](comparisons/replicate_tables.py) keeps the repeated cells separate.

### Adaptations

- **Object-wise** follows the per-object jobs, assembly and checks of LiteReality-Agent. The [adapter](benchmark/external/) estimates a layout from RGB-D. All six attempts failed native publication. Three yielded source rebuilds that could be scored.
- **3D feedback** follows the geometry and appearance stages of AHa-3D. [Input preparation](comparisons/aha_inputs.py) uses measured depth and poses. The [adapter](comparisons/aha_run.py) omits GPU X-ray and automatic view suggestions. One room needed offline recovery.
- **GAMES** is documented in the [recovery code](comparisons/games_rebuild.py). After recovery, three rooms reached initialization and none completed the native appearance stage. Other geometric and feed-forward controls are supplementary.

Scores apply to the implementations and recovery paths used in this study. They do not measure the performance reported by the upstream authors.

## Sources and exclusions

| Scope | Upstream resources | What is included here |
| --- | --- | --- |
| Workflows | [LiteReality-Agent](https://github.com/LiteReality/LiteReality-Agent/tree/28ffe1fd4a1b03c93f1877a33a8bc9b806f72fe1), [AHa-3D](https://arxiv.org/abs/2612.15487), [GAMES](https://arxiv.org/abs/2612.23639) | Study-specific control logic and measurements. The five patches against upstream repositories are excluded. |
| Tools | [Blender](https://www.blender.org/), [SAM 2](https://github.com/facebookresearch/sam2), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Atlas](https://docs.atlas.worldlabs.ai/atlas-generate) | Routing, fitting, audit scripts and numerical source traces. Obtain any models, accounts and tools separately. |
| Inputs | [Dataset credits and licenses](#dataset-credits-and-licenses) | Identifiers, split information, derived measurements and selected reference images in the paper |

The two included diffs target this study's own runner and RGB conversion code. The LiteReality provider and preview patches, AHa-3D subscription patch and GAMES subscription and recovery patches modify other projects and are omitted. Historical setup scripts and optional integration tests referring to those patches need separately provisioned adaptations. They are outside the offline workflow.

## Dataset credits and licenses

The paper pairs reference frames from the datasets with renders of rooms reconstructed by the agents. For display we rotated, resized or cropped images, arranged them in panels and added labels or measurement overlays. The reference images in [paper/](paper/), including the `*-R.png` crops, retain their original terms. The [software license](LICENSE) does not grant rights to the datasets or these images.

| Source | Material used | Attribution and terms |
| --- | --- | --- |
| [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) | Four validation sequences, camera poses and object annotations | Apple Inc. © 2021. See [Baruch et al.](https://arxiv.org/abs/2111.08897) and the [Apple license](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE), including its conditions on redistribution and commercial use. |
| [MuSHRoom](https://github.com/TUTvision/MuSHRoom) | Honka, Coffee Room and Olohuone iPhone sequences | Xuqian Ren, [*iPhone dataset (Basic Data)*, v3](https://doi.org/10.5281/zenodo.10230733), Zenodo, 2023. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) requires attribution, a license link and a description of changes. See also [Ren et al., WACV 2024](https://xuqianren.github.io/publications/MuSHRoom/). |
| [Replica](https://github.com/facebookresearch/Replica-Dataset) | RGB-D renderings of room0 and room1 | [Straub et al.](https://arxiv.org/abs/1906.05797) provided the underlying scenes. The [Replica Dataset Research Terms](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE) limit use to noncommercial or nonprofit research or education and set conditions on sharing access. |

The authors of [iMAP (Sucar et al., ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/papers/Sucar_iMAP_Implicit_Mapping_and_Positioning_in_Real-Time_ICCV_2021_paper.pdf) generated the Replica trajectories and renderings distributed by [NICE-SLAM (Zhu et al., CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhu_NICE-SLAM_Neural_Implicit_Scalable_Encoding_for_SLAM_CVPR_2022_paper.pdf). Follow the [distributor's citation instructions](https://github.com/cvg/nice-slam#replica-1) when using these sequences. Obtain the dataset from its distributor and check the applicable terms before redistributing any images.

## Obtaining the nine room inputs

Skip this section for the offline tables. Only reconstruction needs the source data. After reviewing the terms above, use a separate directory outside the repository. The commands below assume a POSIX shell and Python 3.11+ with `fcntl`. They download data and can use substantial disk space.

**ARKitScenes.** The default `arkit` command in [fetch.py](benchmark/fetch.py) uses the original screening list. Room `48018375` joined the study later. To download exactly the four reported videos, run this from the repository root. The downloader checks the metadata, visit IDs, validation split and annotation availability.

```sh
export DATA_ROOT="$HOME/3d-agentstudy-inputs"
PYTHONPATH=benchmark python3 - <<'PY'
import os
from pathlib import Path
from fetch import apple, download

root = Path(os.environ["DATA_ROOT"]) / "arkit"
videos = ["42444953", "47430023", "48018375", "41069021"]
for request in apple(root, videos=videos):
    download(*request)
PY
```

**MuSHRoom.** Download `honka_iphone.tar.gz`, `coffee_room_iphone.tar.gz` and `olohuone_iphone.tar.gz` from [Zenodo record 10230733](https://zenodo.org/records/10230733) into `$DATA_ROOT/mushroom/`. Check each file against the published MD5. The historical `mushroom` command also downloads other captures.

**Replica.** Run `python3 benchmark/fetch.py "$DATA_ROOT" replica` to obtain the full [NICE-SLAM archive](https://github.com/cvg/nice-slam/blob/master/scripts/download_replica.sh) and an integrity receipt. The study uses only room0 and room1. The [reader](benchmark/replica.py) also checks three earlier candidates.

The conversion scripts for [ARKitScenes](benchmark/prepare_arkit.py), [MuSHRoom](benchmark/prepare_mushroom.py) and [Replica](benchmark/replica.py) describe the camera and split conventions. The [registration file](benchmark/candidate-inputs.json) includes additional screening candidates. Use the [room table](#rooms-and-labels) to identify the nine reported rooms.

## Research environment

| Task | Dependencies and access |
| --- | --- |
| Check the archived numerical results | Python 3.10+ standard library. No downloads, accounts, GPU or Blender required. |
| Inspect or convert RGB-D data | Python 3.11+, NumPy, SciPy and Pillow. The overlap checks use OpenCV. The optional tracking tools also use pycolmap. |
| Run the historical controllers | Isolated Linux GPU worker with systemd, Python 3.11, PyTorch 2.7.1 with CUDA 12.6, OpenCV 4.10, NumPy, SciPy, Pillow, SAM 2.1 Hiera Small, Blender 5.1.2 and g++ with C++17 for [fitting](runner/fit/depth_fit.py). These are study environment details, not a portable installation recipe. |
| Edit and generate assets | The study used Codex CLI 0.174.0 with GPT-6.3 Astra access, a separate TRELLIS.2 installation and access to Atlas for eligible repairs. These tools can incur charges. |
| Recompute perceptual scores from images | [LPIPS](benchmark/perceptual.py) with PyTorch, SqueezeNet 1.1 and the LPIPS v0.1 squeeze weights. The evaluator checks both weight files by digest. |

The [launcher](runner/isolate) expects `CODEX_BIN`, `BLENDER_DIR`, `ROOM_LIBS` and `ROOM_PYLIBS`. [Segmentation](runner/proposals.py) reads `SAM2_CHECKPOINT`. Check the systemd mount paths, service permissions, device access and account bindings before adapting these scripts. Keep credentials and raw scans outside the checkout. The [scope](#scope-of-the-release) below lists additional inputs needed for full runs.

## Scope of the release

The numerical entry point reads the frozen measurements and rebuilds derived tables. It does not regenerate the original RGB-D measurements or call a reviewer. The numeric inputs for replication are in [records](outputs/replicate-01/records/). The blind-evaluation code checks the diagnostic sample only. No participant assignments, answer keys or raw room scans are bundled.

The reconstruction code records the research setup. Its controllers rely on a separately provisioned Linux GPU worker, systemd isolation, study manifests, pinned upstream checkouts, model access, Blender and separately obtained data. Several files refer to the original worker layout. Remote job identifiers in the recovery fixtures have been replaced with stable local labels, and fixture checksums refer to those copies.

For numerical verification, use Python 3.10+ and run `python3 reproduce.py`. The program checks [SHA256SUMS](SHA256SUMS) before computation. The archived measurement files stay unchanged. To see only the reviewer analysis, run `python3 judge_consistency.py`.

The worker scripts record a particular research environment. Inspect the data paths, account bindings, network policy, job limits and external calls before adapting them. The supported offline command never invokes the worker or requires credentials.

### Optional controller tests

The POSIX test suites use a scientific Python environment with Python 3.11+, NumPy, Pillow, SciPy and OpenCV. Additional adapter tests require upstream source trees. Tests that require missing external components report skips.

```sh
export PYTHONPATH=runner:runner/fit:benchmark:benchmark/external:amendments:comparisons
python3 -B -m unittest discover -s comparisons -p 'test_*.py'
python3 -B -m unittest discover -s amendments -p 'test_*.py'
```

## Build the paper

The [44-page draft](paper/3D-AgentStudy.pdf) includes the appendix and has not been peer reviewed. The [LaTeX source](paper/3D-AgentStudy.tex) and figures are self-contained. With TeX Live, latexmk, pdfLaTeX, newtx and TikZ installed, run these commands from the repository root.

```sh
cd paper
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build 3D-AgentStudy.tex
```

The compiled copy goes to `paper/build/3D-AgentStudy.pdf`. Building the paper does not run the agents or recalculate the study results.
