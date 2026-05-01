# EndoLive

![Example output from endolive](img/endolive_example.png)

EndoLive is a dual-model architecture based on ConStructS and HyPER-GAN for real-time cadaveric to live endoscopic style transfer. The model runs at ~55fps on an M2 Apple Vision Pro.

*Notes for CS 2770: Calvin and I worked on this project on a shared lab compute server folder without a Git repository, so this was all committed at once for the final paper.* 

### Installing Dependencies
To install dependencies, run the following:
> `conda env create -f environment.yml -n endolive`

> `conda activate endolive`

### Training a Model
To train a model, follow the instructions for ConStructS to train a model. Then, use the `ConStructS/tools/infer_dataset.py` tool to generate training data for HyPER-GAN. Then, follow the instructions for HyPER-GAN to train a model and use the paired images exported by the script. Happy infererencing!

### Testing a Model
After the model is trained, you can perform small video inferences with the `HyPER-GAN/video_test.py` tool or evaluate some perceptual metrics with `HyPER-GAN/evaluate.py`.

