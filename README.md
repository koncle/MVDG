## Updates
- [2026.12] Code for our TKDE extension **MVDG++** is released.
- [2022.08] Code for **MVDG** (ECCV 2022) is released.


## Introduction

The official implementation of:
- **MVDG** (ECCV 2022): [MVDG: A Unified Multi-view Framework for Domain Generalization](https://arxiv.org/abs/2112.12329)
- **MVDG++** (TKDE): *MVDG++: A Unified Multi-view Framework for Domain Generalization*

![](imgs/mvdg++_together.png)

In **MVDG++**, we further extend the framework with temporal regularization during training and Confidence-Aware Multi-View Prediction (CA-MVP) to reduce test-time computational cost:

![](imgs/camvp.png)


## Install packages
pytorch version >= 1.8, otherwise some errors may occur.

```bash
conda install pytorch torchvision cudatoolkit
conda install matplotlib tqdm tensorboardX
```


## Run the code

There are two implementations of MVRML: a vanilla version (`models/mvrml.py`) and a paralleled version (`models/mvrml_dist.py`). The paralleled version trains faster but requires multiple GPUs (same as the number of trajectories).

To run MVRML / MVDG++, change `--data-root` according to your dataset folder and run:

```bash
bash script/mvrml.sh
```

For multi-GPU distributed training on PACS, VLCS, or OfficeHome:

```bash
bash script/mvrml_dist.sh
bash script/mvrml_dist_VLCS.sh
bash script/mvrml_dist_OH.sh
```

After the model has been trained, MVP / CA-MVP can be applied to the trained model with:

```bash
bash script/MVP.sh
```


## Citation

If you find this code useful for your research, please consider citing:

```bibtex
@inproceedings{zhang2022mvdg,
  title={MVDG: A Unified Multi-view Framework for Domain Generalization},
  author={Zhang, Jian and Qi, Lei and Shi, Yinghuan and Gao, Yang},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022}
}

@article{zhang2026mvdgpp,
  title={MVDG++: A Unified Multi-view Framework for Domain Generalization},
  author={Zhang, Jian and Qi, Lei and Shi, Yinghuan and Gao, Yang},
  journal={IEEE Transactions on Knowledge and Data Engineering (TKDE)},
  year={2026}
}
```
