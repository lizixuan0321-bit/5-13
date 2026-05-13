# Multi-Scale-Feature-Selection-and-Interaction-Network
![Alt text](./model_overall.png)

## :heavy_check_mark: Requirements
* Ubuntu 16.04
* Python 3.7
* [CUDA 12.1](https://developer.nvidia.com/cuda-toolkit)
* [PyTorch 1.12.0](https://pytorch.org)

## Data Preparation
  
The following datasets are used in our paper:

UC Merced Land: [Dataset Page](http://weegee.vision.ucmerced.edu/datasets/landuse.html)

WHU-RS19：[Dataset Page](https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html)

AID：[Dataset Page](https://captain-whu.github.io/AID/)

Stanford Dogs: [Dataset Page](http://vision.stanford.edu/aditya86/ImageNetDogs/)

Stanford Cars: [Dataset Page](https://drive.google.com/file/d/1ImEPQH5gHpSE_Mlq8bRvxxcUXOwdHIeF/view)

CUB_200_2011: [Dataset Page](https://www.vision.caltech.edu/datasets/cub_200_2011/)

### Train
Running the shell script ```train.sh``` will train the model with hyperparameters matching our paper.

### Test
Running the shell script ```test.sh``` will evaluate the model with hyperparameters matching our paper.

### Table 6 style metrics (Params / FLOPs / Mem / Time)
- **Static metrics** (Params, FLOPs, Mem): from the `MFSIN` code directory run  
  `python benchmark_table6.py -dataset <name> -no_wandb`  
  (requires `pip install fvcore`).
- **Time (mean train-only seconds, epochs 2–6)**: run training with  
  `python train.py ... -log_epoch_time`  
  (uses bare model on a single GPU, no `DataParallel`, fixed seed 0 for this mode).
