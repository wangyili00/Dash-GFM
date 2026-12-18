# Dash-GFM: Accelerating Discrete Flow Matching For Graph Generation

**Accepted at [KDD 2027](https://kdd2027.kdd.org/)**

Dash-GFM accelerates discrete flow matching for graph generation. Direct Endpoint Sampling (DES) predicts a candidate graph from noise in one step, then refines it over a few more steps. On-Policy Refine Training (OPR) teaches the model to correct errors in its own predictions.

## Setup

Tested on Linux with Python 3.9, PyTorch 2.4, NumPy 1.23 and NetworkX 2.8.7. The code uses CUDA when available and runs on CPU otherwise.

```bash
python -m pip install -r requirements.txt
```

Save [tree.pkl](https://raw.githubusercontent.com/AndreasBergmeister/graph-generation/main/data/tree.pkl) and [planar.pkl](https://raw.githubusercontent.com/AndreasBergmeister/graph-generation/main/data/planar.pkl) in `inputs/`. From the [DeFoG release](https://drive.switch.ch/index.php/s/MG7y2EZoithAywE), copy `tree/tree.ckpt` and `old_env/planar-59999-14h.ckpt` into the same directory.

## Train and sample

```bash
python run.py train tree --data inputs/tree.pkl --init inputs/tree.ckpt
python run.py sample tree

python run.py train planar --data inputs/planar.pkl --init inputs/planar-59999-14h.ckpt
python run.py sample planar
```

Checkpoints and generated graphs are saved in `runs/`.

## Acknowledgments

We thank the [DeFoG](https://github.com/manuelmlmadeira/DeFoG) authors for sharing their code and pretrained checkpoints. Our implementation builds on their Graph Transformer. See [LICENSE](LICENSE).

## Citation

If you use Dash-GFM in your research, please cite our paper.

```bibtex
@inproceedings{wang2027dashgfm,
  title     = {{Dash-GFM}: Accelerating Discrete Flow Matching For Graph Generation},
  author    = {Wang, Yili and Huang, Tairan and Cai, Qianyi and Xu, Yijie and Cui, Yi and Xiong, Hui},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027}
}
```
