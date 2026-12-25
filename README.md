<div align="center">

# Which Fields Need a Solve?<br>Auditing Confidence Scores for Neural Operators

**Cheng Chen**<sup>1,\*,&dagger;</sup> &nbsp;&middot;&nbsp;
**Yi Xu**<sup>1,2,\*</sup> &nbsp;&middot;&nbsp;
**Wenzhuo Lei**<sup>1</sup> &nbsp;&middot;&nbsp;
**Mufan Cao**<sup>1</sup> &nbsp;&middot;&nbsp;
**Weidong Wu**<sup>1</sup> &nbsp;&middot;&nbsp;
**Zhiyuan Cao**<sup>3</sup>

<sup>1</sup>Tongji University (TJU) &nbsp;&middot;&nbsp;
<sup>2</sup>Zhejiang University (ZJU) &nbsp;&middot;&nbsp;
<sup>3</sup>University of Illinois Urbana-Champaign (UIUC)

[![Project Page](https://img.shields.io/badge/Project_Page-alexchenc10.tech%2Fsolve--audit-214b6e?style=flat-square)](https://alexchenc10.tech/solve-audit/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.26149-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.26149)
[![License: MIT](https://img.shields.io/badge/License-MIT-256f73?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](#quick-start)

<br>

<img src="docs/assets/teaser_outlet.png" alt="Matched pressure risk vs. diverging outlet discharge errors across 20,000 Darcy fields" width="100%">

<sub><b>Matched aggregate risk can hide a large verification-queue swap.</b> On 20,000 new Darcy fields, two pressure-matched policies exchange <b>45.6%</b> of solver slots (5,477 model&ndash;field pairs per group) with nearly equal pressure error (0.962% vs. 0.961%) yet sharply different eastern outlet discharge error (3.40% vs. 2.13%).</sub>

</div>

---

## Key Highlights

| Finding | Headline Number |
| --- | --- |
| **Matched-risk queue exchange** (20k Darcy fields) | **45.6%** of solver slots swapped; **+19.4%** relative discharge gain at equal CPU time |
| **Target reversal at 20% quota** (4 PDE tasks, 8 scores) | Equation defect leads field loss in **4/4** tasks, physical observables in **1/4** |
| **Observable-projected covariance** (64&sup3; phase fields) | Dense projection lifts free-energy recovery **13.17% &rarr; 25.55%** at 100 checks |
| **Partial-solve budget reversal** (2 ms/arrival mixed stream) | Residual screening **1.37%** vs. random **4.32%** vs. predicted gain **9.36%** |

<p align="center">
  <img src="docs/assets/target_reversal.png" alt="Target reversal between equation defect and ensemble spread" width="92%">
</p>

<p align="center">
  <img src="docs/assets/physics_closure.png" alt="Weak scattering, contrast drift, and Maxwell phase error decomposition" width="96%">
</p>

## Repository Structure

```text
solve-audit/
├── docs/                                 # Project page (https://alexchenc10.tech/solve-audit/)
│   ├── index.html                        # Interactive results, gallery, lightbox & BibTeX
│   ├── styles.css
│   ├── app.js
│   └── assets/                           # High-DPI figures, social card & preprint PDF
├── src/
│   ├── outlet_exchange_audit.py          # Matched pressure-risk vs. outlet discharge audit
│   ├── multi_loss_dispatch.py            # Fixed-quota dispatch across 8 scores & observables
│   ├── phase3d_covariance_projection.py  # All-parameter linearized covariance projection
│   └── cost_aware_replay.py              # Budgeted, deadline & streaming replay vs. oracle
├── examples/
│   └── quickstart_demo.py                # Zero-GPU NumPy demo (no external data needed)
├── tests/
│   └── test_quickstart.py                # Unit checks for exchange & gain identities
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
git clone https://github.com/ceasonen/solve-audit.git
cd solve-audit
pip install -r requirements.txt

# Run the self-contained NumPy demo (exchange identity & budget reversal)
python3 examples/quickstart_demo.py

# Run unit tests
python3 -m pytest tests/
```

## Notes

- `examples/quickstart_demo.py` runs out of the box with only `numpy`.
- The scripts in `src/` are minimal reference implementations extracted from the full experimental pipeline. Running them end-to-end requires the corresponding trained checkpoints and datasets (and for `outlet_exchange_audit.py`, the Darcy operator/model helpers `cross_basis_data` and `darcy_fno`).

## Citation

```bibtex
@misc{chen2026fieldsneedsolveauditing,
      title={Which Fields Need a Solve? Auditing Confidence Scores for Neural Operators}, 
      author={Cheng Chen and Yi Xu and Wenzhuo Lei and Mufan Cao and Weidong Wu and Zhiyuan Cao},
      year={2026},
      eprint={2612.26149},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.26149}, 
}
```

## License

Released under the [MIT License](LICENSE).
