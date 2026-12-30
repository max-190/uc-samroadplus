<div align="center">

<h1>A Critique of SAM-Road++ and Additions</h1>

</div>

## Critique
add critique

## Additions
add additions 

## Installation
You need the following:
- an Nvidia GPU with latest CUDA and driver.
- the latest pytorch.
- pytorch lightning.
- wandb.
- Go, just for the APLS metric.
- and pip install whatever is missing.

## Getting Started

### SAM Preparation
Download the ViT-B checkpoint from the official SAM directory. Put it under:  
```
-sam_road++  
--sam_ckpts  
---sam_vit_b_01ec64.pth  
```

### Data Preparation
Refer to the instructions in the sam_road repo to download City-scale and SpaceNet datasets, and download the Global-scal dataset of Hugging Face.
Put them in the main directory, structure like:  
```
-sam_road++  
--cityscale  
---20cities  
--spacenet  
---RGB_1.0_meter
--Global-Scale  
```
And run python generate_labes.py under the directories.

### Training
City-scale dataset:  

```
python train.py --config=config/toponet_vitb_512_cityscale.yaml  
```

Glbale-scale dataset:
```
python train.py --config=config/toponet_vitb_512_globalscale.yaml
```


SpaceNet dataset:
```
python train.py --config=config/toponet_vitb_256_spacenet.yaml 
```


### Inference
```
python inferencer.py 
--config=path_to_the_same_config_for_training--checkpoint=path_to_ckpt  
```

### Test
For APLS and TOPO metrics, please move to [Sat2Graph](https://github.com/songtaohe/Sat2Graph). 


## Acknowledgement
We sincerely appreciate the authors of the following codebases which made this project possible:
- [Segment Anything Model](https://github.com/facebookresearch/segment-anything)  
- [SAM_Road](https://github.com/htcr/sam_road) 
- [Sat2Graph](https://github.com/songtaohe/Sat2Graph)
- [SAMed](https://github.com/hitachinsk/SAMed)  
- [Detectron2](https://github.com/facebookresearch/detectron2)  

## TODO List
- [x] Basic instructions
- [ ] Organize configs
- [x] Add dependency list
- [ ] Add demos
- [ ] Add trained checkpoints
